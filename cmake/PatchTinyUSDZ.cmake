# Applies small, idempotent fixes to the pinned TinyUSDZ sources (TINYUSDZ_SRC_DIR).
# The fixes edit the downloaded copy in place and are re-checked on every configure.
# If the expected code is not found (e.g. after changing TINYUSDZ_GIT_TAG) a warning
# is printed instead of failing silently.

# gpt_patch_tinyusdz(<file> <marker> <description> REGEX|REPLACE <match> <replacement>)
#   REGEX   : string(REGEX REPLACE) on every match
#   REPLACE : literal string(REPLACE)
function(gpt_patch_tinyusdz file marker description mode match replacement)
    set(path "${TINYUSDZ_SRC_DIR}/${file}")
    if(NOT EXISTS "${path}")
        message(WARNING "TinyUSDZ patch NOT applied (${description}): '${path}' does not exist.")
        return()
    endif()
    file(READ "${path}" txt)
    string(FIND "${txt}" "${marker}" already)
    if(NOT already EQUAL -1)
        message(STATUS "TinyUSDZ: ${file} patch already applied (${description})")
        return()
    endif()
    if(mode STREQUAL "REGEX")
        string(REGEX MATCHALL "${match}" hits "${txt}")
        list(LENGTH hits count)
        if(count GREATER 0)
            string(REGEX REPLACE "${match}" "${replacement}" txt "${txt}")
        endif()
    else()
        string(FIND "${txt}" "${match}" pos)
        set(count 0)
        if(NOT pos EQUAL -1)
            set(count 1)
            string(REPLACE "${match}" "${replacement}" txt "${txt}")
        endif()
    endif()
    if(count EQUAL 0)
        message(WARNING "TinyUSDZ patch NOT applied (${description}): expected code not found in ${file} "
                        "(TINYUSDZ_GIT_TAG='${TINYUSDZ_GIT_TAG}'). The fix may be upstream already, or the code "
                        "changed - re-test loading the affected kind of .usdc file.")
        return()
    endif()
    file(WRITE "${path}" "${txt}")
    message(STATUS "TinyUSDZ: patched ${file} (${description})")
endfunction()

# 1) crate-reader: child de-duplication keys on the bare element name, so a prim child
#    and a property with the same name under one parent (e.g. a PointInstancer's
#    `rel prototypes` next to a `prototypes` scope, as written by Blender) make .usdc
#    loading fail with "BuildNodeHierarchy(): Invalid path index".  Key property
#    children with a '.' prefix instead.
gpt_patch_tinyusdz(crate-reader.cc "GPT_PROPERTY_CHILD_KEY" "prim/property child name collision"
    REGEX
    "AddChildren\\(([ \t\r\n]*)name, pathIdx\\)"
    "AddChildren(\\1(_paths[pathIdx].is_property_path() ? std::string(\".\") + name : name) /* GPT_PROPERTY_CHILD_KEY */, pathIdx)")

# 2) prim-types: ValidatePrimElementName only accepts ASCII [A-Za-z_][A-Za-z0-9_]*.
#    Since USD 24.03 prim names may contain Unicode (UTF-8) characters, and Blender
#    writes localized node names such as "BSDF_guidée", so such files fail with
#    "ReconstructPrimNode(): Invalid Prim name".  The original also calls
#    std::isdigit/isalpha on negative chars for UTF-8 bytes (undefined behaviour,
#    asserts in the MSVC debug runtime).  Replace it with a version that keeps the
#    ASCII rules and accepts UTF-8 bytes (>= 0x80) as identifier characters.
gpt_patch_tinyusdz(prim-types.cc "GPT_UTF8_PRIM_NAMES" "UTF-8 prim names"
    REPLACE
    "bool ValidatePrimElementName(const std::string &name) {"
    [=[// GPT_UTF8_PRIM_NAMES: patched by GPU Path Tracer (cmake/PatchTinyUSDZ.cmake).
bool ValidatePrimElementName(const std::string &name) {
  if (name.empty()) {
    return false;
  }
  const unsigned char first = static_cast<unsigned char>(name[0]);
  if (first >= '0' && first <= '9') {
    return false;
  }
  for (const char ch : name) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c >= 0x80) continue;  // UTF-8 encoded Unicode identifier character (USD 24.03+)
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') continue;
    return false;
  }
  return true;
}

// Original TinyUSDZ v0.9.1 (ASCII-only) implementation, kept unused for reference.
static bool ValidatePrimElementName_ascii_original(const std::string &name) {]=])

# 3) stage: Stage::GetPrimAtPath caches only paths it has already found; every new
#    path is a brute-force walk of the whole prim tree that builds a path string per
#    node.  Tydra looks up every mesh, material and shader by path, so loading is
#    O(prims^2) - on a 21k-prim Blender house this was ~40% of the total load time.
#    On the first miss, index ALL prim paths in one O(N) pass instead.  The cache is
#    already cleared whenever the stage changes (`_dirty`), which also drops the index.
gpt_patch_tinyusdz(stage.cc "GPT_PRIM_PATH_INDEX" "O(1) prim path lookup"
    REGEX
    "// Brute-force search\\.([\r\n]+)  for \\(const auto &parent : _root_nodes\\) \\{"
    [=[// GPT_PRIM_PATH_INDEX: patched by GPU Path Tracer (cmake/PatchTinyUSDZ.cmake).
  // Build a complete path -> Prim index once, then answer every lookup from it.
  {
    static const std::string kIndexComplete("#gpt-prim-path-index-complete");  // never a valid prim path
    if (!_prim_path_cache.count(kIndexComplete)) {
      struct Indexer {
        std::map<std::string, const Prim *> &index;
        void add(const Prim &prim, const std::string &parentPath) {
          const std::string abs = parentPath + "/" + prim.element_path().prim_part();
          index.emplace(abs, &prim);
          for (const auto &child : prim.children()) add(child, abs);
        }
      };
      Indexer indexer{_prim_path_cache};
      for (const auto &root : _root_nodes) indexer.add(root, "");
      _prim_path_cache[kIndexComplete] = nullptr;
    }
    auto hit = _prim_path_cache.find(path.prim_part());
    if (hit != _prim_path_cache.end() && hit->second) {
      return hit->second;
    }
    return nonstd::make_unexpected("Cannot find path <" + path.full_path_name() + "> in the Stage.");
  }

  // Brute-force search (no longer reached).\1  for (const auto &parent : _root_nodes) {]=])
