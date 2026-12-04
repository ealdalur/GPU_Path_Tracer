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

# 4) Load progress.  Parsing and the Tydra conversion are single long calls (~25 s for a
#    500 MB Blender house), so the app can't show what they are doing.  These patches
#    call an optional C hook, `gpt_tinyusdz_progress_hook`, that the application defines
#    (src/scene/UsdLoader.cpp):
#      kind 0: USDC reader starts crate section `what` (Tokens, Fields, ..., BuildLiveFieldSets)
#      kind 1: USDC reader rebuilt prim `done` of `total`
#      kind 2: Tydra visits prim `what` (a path) while converting meshes / materials
#    The hook pointer is null unless the app is loading, so other users pay one test.
set(_gpt_progress_decl [=[

// GPT_PROGRESS_HOOK: patched by GPU Path Tracer (cmake/PatchTinyUSDZ.cmake).
// Optional load-progress callback, defined and set by the application.
extern "C" void (*gpt_tinyusdz_progress_hook)(int kind, const char *what, unsigned long long done,
                                              unsigned long long total);
#define GPT_TINYUSDZ_PROGRESS(kind, what, done, total)                                  \
  do {                                                                                 \
    if (gpt_tinyusdz_progress_hook) gpt_tinyusdz_progress_hook((kind), (what), (done), (total)); \
  } while (0)
]=])
gpt_patch_tinyusdz(usdc-reader.cc "GPT_PROGRESS_HOOK" "progress hook declaration (USDC)"
    REPLACE
    [=[#include "usdc-reader.hh"]=]
    "#include \"usdc-reader.hh\"${_gpt_progress_decl}")
gpt_patch_tinyusdz(usdc-reader.cc "GPT_PROGRESS_CRATE" "progress: USDC crate sections"
    REGEX
    [=[if [(]!crate_reader->(ReadTokens|ReadStrings|ReadFields|ReadFieldSets|ReadPaths|ReadSpecs|BuildLiveFieldSets)[(][)][)] [{]]=]
    [=[GPT_TINYUSDZ_PROGRESS(0, "\1", 0, 0); /* GPT_PROGRESS_CRATE */ if (!crate_reader->\1()) {]=])
gpt_patch_tinyusdz(usdc-reader.cc "GPT_PROGRESS_PRIMS" "progress: USDC prim reconstruction"
    REGEX
    [=[(bool USDCReader::Impl::ReconstructPrimRecursively[(][^{]*Stage [*]stage[)] [{])]=]
    [=[\1
  { /* GPT_PROGRESS_PRIMS */
    static thread_local unsigned long long gpt_done = 0;
    if (parent < 0) gpt_done = 0;
    GPT_TINYUSDZ_PROGRESS(1, "", ++gpt_done, (unsigned long long)_nodes.size());
  }]=])
gpt_patch_tinyusdz(tydra/render-data.cc "GPT_PROGRESS_HOOK" "progress hook declaration (Tydra)"
    REPLACE
    [=[#include "tydra/shader-network.hh"]=]
    "#include \"tydra/shader-network.hh\"${_gpt_progress_decl}")
gpt_patch_tinyusdz(tydra/render-data.cc "GPT_PROGRESS_TYDRA" "progress: Tydra prim visits"
    REGEX
    [=[(bool MeshVisitor[(]const tinyusdz::Path &abs_path, const tinyusdz::Prim &prim,[^{]*std::string [*]err[)] [{])]=]
    [=[\1
  GPT_TINYUSDZ_PROGRESS(2, abs_path.full_path_name().c_str(), 0, 0); /* GPT_PROGRESS_TYDRA */]=])

# 5. usdc-reader.cc: the USDC (crate) reader never reconstructs RectLight prims - its
#    type-name dispatch lists SphereLight, DiskLight, CylinderLight, DistantLight and
#    DomeLight but not RectLight, so they were dropped with "unsupported prim type"
#    (prim-reconstruct.cc has the RectLight reader; the USDA reader uses it).
gpt_patch_tinyusdz(usdc-reader.cc "GPT_RECTLIGHT_USDC" "RectLight prims in USDC files"
    REPLACE
    [=[RECONSTRUCT_PRIM_DECL(DiskLight);]=]
    [=[RECONSTRUCT_PRIM_DECL(DiskLight);
RECONSTRUCT_PRIM_DECL(RectLight); /* GPT_RECTLIGHT_USDC */]=])
gpt_patch_tinyusdz(usdc-reader.cc "GPT_RECTLIGHT_DISPATCH" "RectLight prims in USDC files (dispatch)"
    REPLACE
    [=[  RECONSTRUCT_PRIM(SphereLight, typeName, prim_name, spec)]=]
    [=[  RECONSTRUCT_PRIM(SphereLight, typeName, prim_name, spec)
  RECONSTRUCT_PRIM(RectLight, typeName, prim_name, spec) /* GPT_RECTLIGHT_DISPATCH */]=])

# 6. tydra/render-data.cc: a UsdPreviewSurface input that has BOTH a value and a connection
#    (Blender writes e.g. `float inputs:opacity = 1` plus `inputs:opacity.connect =
#    <.../Image_Texture.outputs:a>`) was read as the plain value: the attribute's
#    is_connection() is "has connections and no value".  In USD the connection wins (the
#    value is only the fallback), so a leaf card's alpha texture was dropped and the card
#    rendered opaque.  Prefer the connection for shader inputs; when it doesn't lead to a
#    UsdUVTexture (e.g. a primvar reader) use the value - the authored one as before, or
#    the schema fallback for a connection-only input (that used to fail the material).
gpt_patch_tinyusdz(tydra/render-data.cc "GPT_CONNTEX_LOOKUP" "shader input connection wins over its value (texture lookup)"
    REPLACE
    [=[  if (!src.is_connection()) {]=]
    [=[  if (!src.has_connections()) { /* GPT_CONNTEX_LOOKUP */]=])
gpt_patch_tinyusdz(tydra/render-data.cc "GPT_CONNTEX_PARAM" "shader input connection wins over its value"
    REPLACE
    [=[  } else if (param.is_connection()) {]=]
    [=[  } else if (param.has_connections()) { /* GPT_CONNTEX_PARAM */]=])
gpt_patch_tinyusdz(tydra/render-data.cc "GPT_CONNTEX_FALLBACK" "shader input value as fallback for a non-texture connection"
    REPLACE
    [=[        GetConnectedUVTexture(env.stage, param, &texPath, &ptex, &pshader);

    if (!result) {]=]
    [=[        GetConnectedUVTexture(env.stage, param, &texPath, &ptex, &pshader);

    if (!result) { /* GPT_CONNTEX_FALLBACK */
      // Not a UsdUVTexture: use the attribute's value (authored, else the schema fallback).
      T val;
      if (param.get_value().get(env.timecode, &val)) {
        dst_param.set_value(val);
        return true;
      }
    }
    if (!result) {]=])
