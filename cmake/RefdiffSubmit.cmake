# The stand-in resets the completed submission number to zero between
# cases. A removed device no longer publishes the failed number. Preserve
# the original 2,000-case fixture and compare the entire updated output.
file(READ "${GOLDEN}" expected)
string(REPLACE "\r\n" "\n" expected "${expected}")
string(REGEX REPLACE
  "(fail host GPU device removed after a submission of [^\n]*\nfailed\n= [0-9]+ [0-9]+ fin) [1-9][0-9]* (us )"
  "\\1 0 \\2" expected "${expected}")
set(GOLDEN "${OUT}.expected")
file(WRITE "${GOLDEN}" "${expected}")
include("${CMAKE_CURRENT_LIST_DIR}/RefdiffGolden.cmake")
