# Applies a small, idempotent fix to the pinned TinyUSDZ sources (TINYUSDZ_SRC_DIR).
# The fix edits the downloaded copy in place; it is re-checked on every configure.
#
# crate-reader: child de-duplication keys on the bare element name, so a prim child
# and a property with the same name under one parent (e.g. a PointInstancer's
# `rel prototypes` next to a `prototypes` scope, as written by Blender) make .usdc
# loading fail with "BuildNodeHierarchy(): Invalid path index".  Key property
# children with a '.' prefix instead.
#
# If the expected code is not found (e.g. after changing TINYUSDZ_GIT_TAG) a warning
# is printed: re-test loading .usdc files with a prim/property name collision.
set(_marker    "GPT_PROPERTY_CHILD_KEY")
set(_crate_src "${TINYUSDZ_SRC_DIR}/crate-reader.cc")

if(NOT EXISTS "${_crate_src}")
    message(WARNING "TinyUSDZ patch NOT applied: '${_crate_src}' does not exist. "
                    "USDC files with a prim and a property of the same name may fail to load.")
    return()
endif()

file(READ "${_crate_src}" _txt)
string(FIND "${_txt}" "${_marker}" _already)
if(NOT _already EQUAL -1)
    message(STATUS "TinyUSDZ: crate-reader.cc patch already applied")
    return()
endif()

set(_pattern "AddChildren\\(([ \t\r\n]*)name, pathIdx\\)")
string(REGEX MATCHALL "${_pattern}" _matches "${_txt}")
list(LENGTH _matches _num_matches)
if(_num_matches EQUAL 0)
    message(WARNING "TinyUSDZ patch NOT applied: the expected 'AddChildren(name, pathIdx)' call was not found in "
                    "crate-reader.cc (TINYUSDZ_GIT_TAG='${TINYUSDZ_GIT_TAG}'). The fix may be upstream already, or "
                    "the code changed - verify that .usdc files with PointInstancers still load.")
    return()
endif()

string(REGEX REPLACE "${_pattern}"
    "AddChildren(\\1(_paths[pathIdx].is_property_path() ? std::string(\".\") + name : name) /* ${_marker} */, pathIdx)"
    _patched "${_txt}")
file(WRITE "${_crate_src}" "${_patched}")
message(STATUS "TinyUSDZ: patched crate-reader.cc (prim/property child name collision, ${_num_matches} call sites)")
