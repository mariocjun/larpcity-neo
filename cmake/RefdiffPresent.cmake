# The original Rust comparison remains in the source tree. Native queue
# bookkeeping now retains the planes of a present even before the first
# compute submission. Each corrected line lists the unique input planes.
file(READ "${GOLDEN}" expected)
string(REPLACE "\r\n" "\n" expected "${expected}")
get_filename_component(fixtures "${GOLDEN}" DIRECTORY)
file(STRINGS "${fixtures}/gpu_host_execute_present.txt" planes)
foreach(row IN LISTS planes)
  string(REGEX REPLACE "tex\\[ ([0-9]+:01 )+\\]" "tex[ ]" prior "${row}")
  string(FIND "${expected}" "${prior}\n" index)
  if(prior STREQUAL row OR index EQUAL -1)
    message(FATAL_ERROR "Expected an empty snapshot for ${row}")
  endif()
  string(REPLACE "${prior}\n" "${row}\n" expected "${expected}")
endforeach()
set(GOLDEN "${OUT}.expected")
file(WRITE "${GOLDEN}" "${expected}")
include("${CMAKE_CURRENT_LIST_DIR}/RefdiffGolden.cmake")
