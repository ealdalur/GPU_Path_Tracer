#include "scene/UsdLoader.h"

#include "core/CudaCheck.h"
#include "scene/EnvironmentCdf.h"
#include "scene/ImageLoader.h"

// TinyUSDZ
#include "composition.hh"
#include "io-util.hh"
#include "tinyusdz.hh"
#include "tydra/render-data.hh"
#include "tydra/scene-access.hh"
#include "usdGeom.hh"
#include "usdLux.hh"
#include "value-types.hh"

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <numeric>
#include <thread>
#include <type_traits>
#include <unordered_map>

namespace fs = std::filesystem;
namespace tu = tinyusdz;
namespace ty = tinyusdz::tydra;

// ---------------------------------------------------------------------------
//  TinyUSDZ load progress
// ---------------------------------------------------------------------------
// cmake/PatchTinyUSDZ.cmake makes the USDC reader and Tydra call this hook (null when no
// load is reporting progress).  kind 0: crate section `what` starts; 1: USDC prim `done`
// of `total` rebuilt; 2: Tydra visits prim `what`.
namespace {
struct TinyUsdzProgressState {
    gpt::LoadProgress* progress = nullptr;
    int                section  = 0;   // crate sections started in this file
    unsigned long long tydraVisited = 0, tydraTotal = 0;
};
TinyUsdzProgressState g_tinyusdzProgress;

// Share of the parse stage spent reading crate sections (BuildLiveFieldSets unpacks every
// field value); the rest is rebuilding prims.  Measured on a 500 MB Blender house.
constexpr float kCrateSectionsShare = 0.20f;
constexpr int   kCrateSections      = 7;  // ReadTokens ... ReadSpecs, BuildLiveFieldSets
}  // namespace

extern "C" {
void (*gpt_tinyusdz_progress_hook)(int kind, const char* what, unsigned long long done,
                                   unsigned long long total) = nullptr;

static void gptTinyusdzProgress(int kind, const char* what, unsigned long long done, unsigned long long total) {
    TinyUsdzProgressState& g = g_tinyusdzProgress;
    if (!g.progress) return;
    char line[512];
    switch (kind) {
        case 0: {  // a crate section starts
            static const std::pair<const char*, const char*> kNames[] = {
                {"ReadTokens", "tokens"},           {"ReadStrings", "strings"}, {"ReadFields", "fields"},
                {"ReadFieldSets", "field sets"},    {"ReadPaths", "paths"},     {"ReadSpecs", "specs"},
                {"BuildLiveFieldSets", "unpacking property values"}};
            const char* name = what;
            for (const auto& n : kNames)
                if (std::strcmp(what, n.first) == 0) name = n.second;
            if (std::strcmp(what, "ReadTokens") == 0) g.section = 0;  // first section of a file
            const float f = kCrateSectionsShare * float(std::min(g.section, kCrateSections)) / kCrateSections;
            ++g.section;
            std::snprintf(line, sizeof(line), "Reading the binary (crate) file: %s", name);
            g.progress->update(f, line);
            break;
        }
        case 1:  // a prim was rebuilt
            if (total > 0 && (done == total || g.progress->due())) {
                std::snprintf(line, sizeof(line), "Building prims: %llu / %llu", done, total);
                g.progress->update(kCrateSectionsShare + (1.0f - kCrateSectionsShare) * float(double(done) / double(total)), line);
            }
            break;
        case 2:  // Tydra visits a prim
            ++g.tydraVisited;
            if (g.tydraTotal > 0 && g.progress->due()) {
                std::snprintf(line, sizeof(line), "Prim %llu / %llu: %s", g.tydraVisited, g.tydraTotal, what ? what : "");
                g.progress->update(float(double(g.tydraVisited) / double(g.tydraTotal)), line);
            }
            break;
        default: break;
    }
}
}  // extern "C"

namespace gpt {
namespace {

constexpr double kTime = tu::value::TimeCode::Default();

// USD matrices are row-major with row vectors (v' = v * M, translation in row 3).
// glm is column-major with column vectors; the element layout is identical.
glm::mat4 toGlm(const tu::value::matrix4d& m) {
    glm::dmat4 g(1.0);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) g[i][j] = m.m[i][j];
    return glm::mat4(g);
}

fs::path fromUtf8(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }
std::string toUtf8(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

// Thickness of a set of points relative to its size: sqrt(smallest / largest eigenvalue
// of their covariance) (rotation invariant).  A flat sheet of thickness t and width w
// gives ~t/w; a sphere gives 1.
float thicknessRatio(const std::vector<glm::vec3>& points) {
    const size_t n = points.size();
    if (n < 4) return 0.0f;
    glm::dvec3 mean(0.0);
    for (const auto& p : points) mean += glm::dvec3(p);
    mean /= double(n);
    double a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
    for (const auto& p : points) {
        const glm::dvec3 d = glm::dvec3(p) - mean;
        a00 += d.x * d.x; a01 += d.x * d.y; a02 += d.x * d.z;
        a11 += d.y * d.y; a12 += d.y * d.z; a22 += d.z * d.z;
    }
    // Eigenvalues of the symmetric 3x3 matrix (Smith's trigonometric method).
    const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    const double q  = (a00 + a11 + a22) / 3.0;
    const double p2 = (a00 - q) * (a00 - q) + (a11 - q) * (a11 - q) + (a22 - q) * (a22 - q) + 2.0 * p1;
    if (p2 <= 1e-30) return 1.0f;  // isotropic
    const double p  = std::sqrt(p2 / 6.0);
    const double b00 = (a00 - q) / p, b11 = (a11 - q) / p, b22 = (a22 - q) / p;
    const double b01 = a01 / p, b02 = a02 / p, b12 = a12 / p;
    const double detB = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
    const double r   = std::clamp(detB / 2.0, -1.0, 1.0);
    const double phi = std::acos(r) / 3.0;
    const double eMax = q + 2.0 * p * std::cos(phi);
    const double eMin = q + 2.0 * p * std::cos(phi + 2.0 * 3.14159265358979323846 / 3.0);
    if (eMax <= 0.0) return 0.0f;
    return float(std::sqrt(std::max(eMin, 0.0) / eMax));
}

// Closed transmissive pieces thinner than this (relative to their width) are treated as
// sheets (panes, shelves, slabs) rather than solid objects.
constexpr float kFlatRatio = 0.04f;

// Re-order a mesh's triangles so each material is one contiguous range, and rebuild
// the sub-mesh list (needed after per-triangle material changes).
void sortTrianglesByMaterial(Mesh& m) {
    const uint32_t n = m.triangleCount();
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return m.triMaterial[a] < m.triMaterial[b]; });
    std::vector<uint32_t> idx(m.indices.size()), mat(n);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t t = order[i];
        idx[i * 3 + 0] = m.indices[t * 3 + 0];
        idx[i * 3 + 1] = m.indices[t * 3 + 1];
        idx[i * 3 + 2] = m.indices[t * 3 + 2];
        mat[i]         = m.triMaterial[t];
    }
    m.indices     = std::move(idx);
    m.triMaterial = std::move(mat);
    m.subMeshes.clear();
    for (uint32_t i = 0; i < n; ++i) {
        if (m.subMeshes.empty() || m.subMeshes.back().material != m.triMaterial[i])
            m.subMeshes.push_back({i * 3, 0u, m.triMaterial[i]});
        m.subMeshes.back().indexCount += 3;
    }
}

bool startsWithPath(const std::string& path, const std::string& prefix) {
    if (prefix.empty() || path.size() < prefix.size()) return false;
    if (path.compare(0, prefix.size(), prefix) != 0) return false;
    return path.size() == prefix.size() || path[prefix.size()] == '/';
}

uint64_t fnv1a(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ---------------------------------------------------------------------------
//  Load-time profiling: wall-clock time per phase, printed with the scene summary.
// ---------------------------------------------------------------------------
struct PhaseTimer {
    using Clock = std::chrono::steady_clock;
    std::vector<std::pair<std::string, double>> rows;
    std::string       current;
    Clock::time_point last = Clock::now();
    // Progress screen: the loader's stages fill [barBegin, barEnd] of the bar.
    LoadProgress* progress = nullptr;
    float         barBegin = 0.0f, barEnd = 1.0f;
    float         reached  = 0.0f;  // loader-relative share of the bar used so far

    // name: row of the printed breakdown.  label: what the progress screen says.  weight:
    // rough share of the whole load (measured on a 500 MB Blender house) - the size of the
    // stage's slice of the progress bar.
    void next(const std::string& name, const std::string& label = {}, float weight = 0.0f) {
        const auto t = Clock::now();
        if (!current.empty()) rows.emplace_back(current, std::chrono::duration<double>(t - last).count());
        current = name;
        last    = t;
        if (progress && !name.empty()) {
            const float b = reached, e = std::min(1.0f, reached + weight);
            reached = e;
            progress->stage(label.empty() ? name : label, barBegin + (barEnd - barBegin) * b,
                            barBegin + (barEnd - barBegin) * e);
        }
    }
    // Progress within the current stage, throttled; `detail` is only formatted when shown.
    template <class DetailFn>
    void update(size_t done, size_t total, DetailFn&& detail) {
        if (!progress || total == 0 || (done + 1 < total && !progress->due())) return;
        progress->update(float(double(done) / double(total)), detail());
    }
    void print() const {
        double total = 0.0;
        for (const auto& r : rows) total += r.second;
        std::printf("  load time breakdown (%.1f s):\n", total);
        for (const auto& r : rows)
            std::printf("    %-34s %7.2f s  %5.1f%%\n", r.first.c_str(), r.second, total > 0 ? 100.0 * r.second / total : 0.0);
    }
};

// ---------------------------------------------------------------------------
//  Stage loading with composition
// ---------------------------------------------------------------------------
// Does any prim (or the stage) carry composition arcs that LoadUSDFromFile leaves unresolved?
bool primHasArcs(const tu::Prim& prim) {
    const auto& m = prim.metas();
    auto nonEmpty = [](const auto& opt) { return opt.has_value() && !opt.value().second.empty(); };
    if (nonEmpty(m.references) || nonEmpty(m.payload) || nonEmpty(m.inherits) || nonEmpty(m.specializes) ||
        nonEmpty(m.variantSets))
        return true;
    for (const auto& child : prim.children())
        if (primHasArcs(child)) return true;
    return false;
}

bool stageHasCompositionArcs(const tu::Stage& stage) {
    if (!stage.metas().subLayers.empty()) return true;
    for (const auto& root : stage.root_prims())
        if (primHasArcs(root)) return true;
    return false;
}

bool loadComposedStage(const std::string& path, tu::Stage& stage, tu::Layer& composedOut, std::string& warn,
                       std::string& err, PhaseTimer& timer) {
    // Parse once as a stage.  This keeps prim types that TinyUSDZ's composition path
    // cannot reconstruct (e.g. PointInstancer) and is all that's needed for files
    // without composition arcs - the common case for Blender exports.
    {
        std::error_code ec;
        const auto bytes = fs::file_size(fromUtf8(path), ec);
        char label[256];
        std::snprintf(label, sizeof(label), ec ? "Parsing the USD file" : "Parsing the USD file (%.0f MB)",
                      ec ? 0.0 : double(bytes) / (1024.0 * 1024.0));
        timer.next("parse USD", label, 0.25f);
    }
    if (!tu::LoadUSDFromFile(path, &stage, &warn, &err)) return false;
    if (tu::IsUSDZ(path) || !stageHasCompositionArcs(stage)) return true;

    // Composition needed: re-read as a layer and resolve the arcs.
    timer.next("composition (re-parse as layer)", "Resolving composition (references, payloads, sublayers)", 0.10f);
    tu::Layer root;
    std::string lerr;
    if (!tu::LoadLayerFromFile(path, &root, &warn, &lerr)) {
        warn += "composition skipped (cannot read '" + path + "' as a layer): " + lerr + "\n";
        return true;  // keep the uncomposed stage
    }

    const std::string baseDir = tu::io::GetBaseDir(path);
    tu::AssetResolutionResolver resolver;
    resolver.set_current_working_path(baseDir);
    resolver.set_search_paths({baseDir});

    tu::Layer src = root;
    std::string cerr;
    if (!tu::ExtractSublayerAssetPaths(src).empty()) {
        tu::Layer composed;
        if (tu::CompositeSublayers(resolver, src, &composed, &warn, &cerr)) src = std::move(composed);
        else warn += "subLayers composition failed: " + cerr + "\n";
    }
    for (int iter = 0; iter < 16; ++iter) {
        bool changed = false;
        if (src.check_unresolved_references()) {
            tu::Layer composed;
            cerr.clear();
            if (tu::CompositeReferences(resolver, src, &composed, &warn, &cerr)) { src = std::move(composed); changed = true; }
            else warn += "references composition failed: " + cerr + "\n";
        }
        if (src.check_unresolved_payload()) {
            tu::Layer composed;
            cerr.clear();
            if (tu::CompositePayload(resolver, src, &composed, &warn, &cerr)) { src = std::move(composed); changed = true; }
            else warn += "payload composition failed: " + cerr + "\n";
        }
        if (src.check_unresolved_inherits()) {
            tu::Layer composed;
            cerr.clear();
            if (tu::CompositeInherits(src, &composed, &warn, &cerr)) { src = std::move(composed); changed = true; }
            else warn += "inherits composition failed: " + cerr + "\n";
        }
        if (src.check_unresolved_variant()) {
            tu::Layer composed;
            cerr.clear();
            if (tu::CompositeVariant(src, &composed, &warn, &cerr)) { src = std::move(composed); changed = true; }
            else warn += "variant composition failed: " + cerr + "\n";
        }
        if (!changed) break;
    }

    tu::Stage composed;
    std::string cerr2;
    if (!tu::LayerToStage(src, &composed, &warn, &cerr2)) {
        warn += "composition failed (" + cerr2 + ") - using the uncomposed stage\n";
        return true;
    }
    composed.metas() = root.metas();  // upAxis, metersPerUnit, ... live on the root layer
    stage       = std::move(composed);
    composedOut = std::move(src);
    return true;
}

// ---------------------------------------------------------------------------
//  Vertex attribute access
// ---------------------------------------------------------------------------
size_t attrElementIndex(const ty::VertexAttribute& a, size_t corner, uint32_t vtx, size_t face) {
    size_t i;
    switch (a.variability) {
        case ty::VertexVariability::Constant:    i = 0; break;
        case ty::VertexVariability::Uniform:     i = face; break;
        case ty::VertexVariability::FaceVarying: i = corner; break;
        default:                                 i = vtx; break;
    }
    if (!a.indices.empty()) i = a.indices[std::min(i, a.indices.size() - 1)];
    return i;
}

template <int N>
bool readAttr(const ty::VertexAttribute& a, size_t i, float* out) {
    const size_t stride = a.stride ? a.stride : sizeof(float) * N * std::max<uint32_t>(1u, a.elementSize);
    if (i * stride + sizeof(float) * N > a.data.size()) return false;
    std::memcpy(out, a.data.data() + i * stride, sizeof(float) * N);
    return true;
}

bool isSharedVariability(const ty::VertexAttribute& a) {
    return a.data.empty() || ((a.variability == ty::VertexVariability::Vertex ||
                               a.variability == ty::VertexVariability::Varying) && a.indices.empty());
}

bool extractMesh(const ty::RenderMesh& rm, const std::vector<uint32_t>& materialRemap, uint32_t defaultMaterial,
                 Mesh& out, std::string& warn) {
    out.name = rm.abs_path;
    const auto& fvi    = rm.faceVertexIndices();
    const auto& counts = rm.faceVertexCounts();
    if (fvi.empty() || rm.points.empty()) return false;
    for (uint32_t c : counts) {
        if (c != 3) {
            warn += "mesh " + rm.abs_path + " is not triangulated; skipped\n";
            return false;
        }
    }
    const size_t numTris = fvi.size() / 3;
    for (uint32_t v : fvi) {
        if (v >= rm.points.size()) {
            warn += "mesh " + rm.abs_path + " has out-of-range indices; skipped\n";
            return false;
        }
    }

    const ty::VertexAttribute* nAttr = (!rm.normals.data.empty() && rm.normals.format == ty::VertexAttributeFormat::Vec3) ? &rm.normals : nullptr;
    const ty::VertexAttribute* uvAttr = nullptr;
    if (auto it = rm.texcoords.find(0); it != rm.texcoords.end() && !it->second.data.empty() &&
                                        it->second.format == ty::VertexAttributeFormat::Vec2)
        uvAttr = &it->second;

    const bool shared = (!nAttr || isSharedVariability(*nAttr)) && (!uvAttr || isSharedVariability(*uvAttr));
    const bool flip   = !rm.is_rightHanded;

    auto fetchVertex = [&](size_t corner, uint32_t vtx, size_t face, glm::vec3& p, glm::vec3& n, glm::vec2& uv) {
        const auto& pt = rm.points[vtx];
        p = glm::vec3(pt[0], pt[1], pt[2]);
        if (nAttr) {
            float t[3] = {0, 0, 1};
            readAttr<3>(*nAttr, attrElementIndex(*nAttr, corner, vtx, face), t);
            n = glm::vec3(t[0], t[1], t[2]);
        }
        if (uvAttr) {
            float t[2] = {0, 0};
            readAttr<2>(*uvAttr, attrElementIndex(*uvAttr, corner, vtx, face), t);
            uv = glm::vec2(t[0], t[1]);
        }
    };

    std::vector<uint32_t> indices;
    if (shared) {
        const size_t nv = rm.points.size();
        out.positions.resize(nv);
        if (nAttr) out.normals.resize(nv);
        if (uvAttr) out.uvs.resize(nv);
        for (size_t v = 0; v < nv; ++v) {
            glm::vec3 n(0, 0, 1);
            glm::vec2 uv(0);
            fetchVertex(v, uint32_t(v), 0, out.positions[v], n, uv);
            if (nAttr) out.normals[v] = n;
            if (uvAttr) out.uvs[v] = uv;
        }
        indices.assign(fvi.begin(), fvi.end());
    } else {
        const size_t nc = fvi.size();
        out.positions.resize(nc);
        if (nAttr) out.normals.resize(nc);
        if (uvAttr) out.uvs.resize(nc);
        indices.resize(nc);
        for (size_t c = 0; c < nc; ++c) {
            glm::vec3 n(0, 0, 1);
            glm::vec2 uv(0);
            fetchVertex(c, fvi[c], c / 3, out.positions[c], n, uv);
            if (nAttr) out.normals[c] = n;
            if (uvAttr) out.uvs[c] = uv;
            indices[c] = uint32_t(c);
        }
    }
    for (auto& n : out.normals) {
        const float l = glm::length(n);
        n = l > 0.0f && std::isfinite(l) ? n / l : glm::vec3(0, 0, 1);
    }
    if (flip)
        for (size_t t = 0; t < numTris; ++t) std::swap(indices[t * 3 + 1], indices[t * 3 + 2]);

    // Per-triangle materials (whole-mesh binding + GeomSubset overrides).
    auto remap = [&](int id) -> uint32_t {
        return (id >= 0 && size_t(id) < materialRemap.size()) ? materialRemap[size_t(id)] : defaultMaterial;
    };
    std::vector<uint32_t> triMat(numTris, remap(rm.material_id));
    for (const auto& kv : rm.material_subsetMap) {
        const ty::MaterialSubset& sub = kv.second;
        if (sub.material_id < 0) continue;
        const uint32_t m = remap(sub.material_id);
        for (int f : sub.indices())
            if (f >= 0 && size_t(f) < numTris) triMat[size_t(f)] = m;
    }

    // Sort triangles by material so the rasterizer can draw contiguous ranges.
    std::vector<uint32_t> order(numTris);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return triMat[a] < triMat[b]; });
    out.indices.resize(numTris * 3);
    out.triMaterial.resize(numTris);
    for (size_t i = 0; i < numTris; ++i) {
        const uint32_t t = order[i];
        out.indices[i * 3 + 0] = indices[t * 3 + 0];
        out.indices[i * 3 + 1] = indices[t * 3 + 1];
        out.indices[i * 3 + 2] = indices[t * 3 + 2];
        out.triMaterial[i]     = triMat[t];
    }
    for (size_t i = 0; i < numTris; ++i) {
        if (out.subMeshes.empty() || out.subMeshes.back().material != out.triMaterial[i])
            out.subMeshes.push_back({uint32_t(i * 3), 0u, out.triMaterial[i]});
        out.subMeshes.back().indexCount += 3;
    }

    out.bmin = out.bmax = out.positions[0];
    for (const auto& p : out.positions) {
        out.bmin = glm::min(out.bmin, p);
        out.bmax = glm::max(out.bmax, p);
    }

    uint64_t h = 1469598103934665603ULL;
    h = fnv1a(h, out.positions.data(), out.positions.size() * sizeof(glm::vec3));
    h = fnv1a(h, out.indices.data(), out.indices.size() * sizeof(uint32_t));
    h = fnv1a(h, out.normals.data(), out.normals.size() * sizeof(glm::vec3));
    h = fnv1a(h, out.uvs.data(), out.uvs.size() * sizeof(glm::vec2));
    h = fnv1a(h, out.triMaterial.data(), out.triMaterial.size() * sizeof(uint32_t));
    out.contentHash = h;
    return true;
}

bool sameMeshContent(const Mesh& a, const Mesh& b) {
    return a.contentHash == b.contentHash && a.positions == b.positions && a.indices == b.indices &&
           a.normals == b.normals && a.uvs == b.uvs && a.triMaterial == b.triMaterial;
}

// ---------------------------------------------------------------------------
//  Lights / instancers gathered from the stage's Xform hierarchy
// ---------------------------------------------------------------------------
struct DomeInfo {
    bool        found = false;
    std::string file;
    float       intensity = 1.0f, exposure = 0.0f;
    glm::vec3   color{1.0f};
    glm::mat4   world{1.0f};
};

struct PointInstancerInfo {
    std::string              path;
    glm::mat4                world{1.0f};
    std::vector<std::string> prototypes;
    std::vector<int32_t>     protoIndices;
    std::vector<glm::vec3>   positions;
    std::vector<glm::quat>   orientations;
    std::vector<glm::vec3>   scales;
};

struct CameraInfo {
    std::string name;
    float     exposureEV = NAN;  // userProperties:ev_exposure (camera prim or its parent Xform)
    glm::mat4 world{1.0f};
    float     focalLength = 50.0f, verticalAperture = 15.2908f, znear = 0.1f, zfar = 10000.0f;
};

struct StageInfo {
    std::vector<CameraInfo>           cameras;   // stage order
    std::vector<LocalLight>           local;     // rect / disk / sphere lights, stage space
    std::string                       lightWarn; // unsupported light features (one line each)
    std::unordered_map<std::string, float> exposureByPath;  // Xform prims with userProperties:ev_exposure
    std::unordered_map<std::string, glm::mat4> worldByPath;
    DomeInfo                          dome;
    std::vector<DistantLight>         distant;   // in stage space (before up-axis conversion)
    std::vector<PointInstancerInfo>   instancers;
    std::unordered_map<std::string, glm::mat4> parentWorld;  // prim path -> parent world matrix
};

template <typename T, typename PropMap>
bool getRawProp(const PropMap& props, const char* name, T& out) {
    auto it = props.find(name);
    if (it == props.end() || !it->second.is_attribute()) return false;
    const tu::Attribute& a = it->second.get_attribute();
    return a.template get_value<T>(&out);  // default (non time-sampled) value
}

// Per-camera exposure written by the exporter as a custom attribute (Blender user property).
template <typename PropMap>
bool userExposure(const PropMap& props, float& ev) {
    double d = 0.0;
    float  f = 0.0f;
    if (getRawProp(props, "userProperties:ev_exposure", d)) { ev = float(d); return true; }
    if (getRawProp(props, "userProperties:ev_exposure", f)) { ev = f; return true; }
    return false;
}

template <typename AttrT, typename T>
void getFallback(const AttrT& attr, T& out) {
    T v;
    if (attr.get_value().get(kTime, &v)) out = v;
}

// UsdLux colorTemperature: the Planckian locus (Kang et al. 2002 approximation of the CIE
// 1931 xy chromaticity, 1667 K .. 25000 K) in linear Rec.709, normalised to luminance 1 -
// the same normalisation as UsdLuxBlackbodyTemperatureAsRgb.
glm::vec3 blackbodyRgb(float kelvin) {
    const double T = std::clamp(double(kelvin), 1667.0, 25000.0);
    const double t = 1e3 / T, t2 = t * t, t3 = t2 * t;
    const double x = T <= 4000.0 ? -0.2661239 * t3 - 0.2343589 * t2 + 0.8776956 * t + 0.179910
                                 : -3.0258469 * t3 + 2.1070379 * t2 + 0.2226347 * t + 0.240390;
    const double x2 = x * x, x3 = x2 * x;
    const double y = T <= 2222.0   ? -1.1063814 * x3 - 1.34811020 * x2 + 2.18555832 * x - 0.20219683
                     : T <= 4000.0 ? -0.9549476 * x3 - 1.37418593 * x2 + 2.09137015 * x - 0.16748867
                                   : 3.0817580 * x3 - 5.87338670 * x2 + 3.75112997 * x - 0.37001483;
    const double X = x / y, Y = 1.0, Z = (1.0 - x - y) / y;
    glm::vec3 c(float(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z),
                float(-0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z),
                float(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z));
    c = glm::max(c, glm::vec3(0.0f));
    const float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    return lum > 0.0f ? c / lum : glm::vec3(1.0f);
}

// Shared UsdLuxLightAPI inputs: color * intensity * 2^exposure (* blackbody colour when
// enableColorTemperature), and normalize.  The schema members are used when TinyUSDZ
// parsed them, the raw inputs:* properties otherwise.
template <typename LightT>
glm::vec3 lightEmission(const LightT& l, bool* normalizeOut = nullptr) {
    float intensity = 1.0f, exposure = 0.0f, kelvin = 6500.0f;
    bool  useKelvin = false, normalize = false;
    tu::value::color3f c{};
    c[0] = c[1] = c[2] = 1.0f;
    getFallback(l.intensity, intensity);
    getFallback(l.exposure, exposure);
    getFallback(l.color, c);
    getFallback(l.colorTemperature, kelvin);
    getFallback(l.enableColorTemperature, useKelvin);
    getFallback(l.normalize, normalize);
    if (!l.intensity.authored()) getRawProp(l.props, "inputs:intensity", intensity);
    if (!l.exposure.authored()) getRawProp(l.props, "inputs:exposure", exposure);
    if (!l.color.authored()) getRawProp(l.props, "inputs:color", c);
    if (!l.colorTemperature.authored()) getRawProp(l.props, "inputs:colorTemperature", kelvin);
    if (!l.enableColorTemperature.authored()) getRawProp(l.props, "inputs:enableColorTemperature", useKelvin);
    if (!l.normalize.authored()) getRawProp(l.props, "inputs:normalize", normalize);
    if (normalizeOut) *normalizeOut = normalize;
    glm::vec3 col(c[0], c[1], c[2]);
    if (useKelvin) col *= blackbodyRgb(kelvin);
    return col * intensity * std::exp2(exposure);
}

template <typename LightT>
float lightFloatInput(const LightT& l, const tu::TypedAttributeWithFallback<tu::Animatable<float>>& attr,
                      const char* rawName, float fallback) {
    float v = fallback;
    getFallback(attr, v);
    if (!attr.authored()) getRawProp(l.props, rawName, v);
    return v;
}

// RectLight / DiskLight / SphereLight -> LocalLight in stage space.  The light's own frame:
// rect width along X, height along Y, emitting towards -Z; disk the same with a radius;
// sphere radius scaled by the mean of the axis scales.  A sphere of (near) zero radius is a
// point light; treatAsPoint on a sphere with a real radius is only a hint (UsdLux lets area-light
// renderers ignore it), so that one keeps its size - same power, softer shadows.
template <typename LightT>
void addLocalLight(const LightT& l, LocalLight::Type type, const std::string& path, const glm::mat4& world,
                   StageInfo& info) {
    LocalLight L;
    L.type = type;
    L.name = path;
    bool normalize = false;
    const glm::vec3 emission = lightEmission(l, &normalize);
    const glm::mat3 M(world);
    const float sx = glm::length(M[0]), sy = glm::length(M[1]), sz = glm::length(M[2]);
    L.center = glm::vec3(world[3]);
    L.axisU  = sx > 0.0f ? M[0] / sx : glm::vec3(1, 0, 0);
    L.axisV  = sy > 0.0f ? M[1] / sy : glm::vec3(0, 1, 0);
    L.normal = glm::normalize(glm::inverseTranspose(M) * glm::vec3(0, 0, -1));
    if constexpr (std::is_same_v<LightT, tu::RectLight>) {
        L.halfU = 0.5f * lightFloatInput(l, l.width, "inputs:width", 1.0f) * sx;
        L.halfV = 0.5f * lightFloatInput(l, l.height, "inputs:height", 1.0f) * sy;
        L.area  = 4.0f * L.halfU * L.halfV;
        if (l.file.authored() || l.props.count("inputs:texture:file"))
            info.lightWarn += "RectLight " + path + ": inputs:texture:file is not supported (uniform emission)\n";
    } else if constexpr (std::is_same_v<LightT, tu::DiskLight>) {
        L.halfU = lightFloatInput(l, l.radius, "inputs:radius", 0.5f) * 0.5f * (sx + sy);
        L.area  = glm::pi<float>() * L.halfU * L.halfU;
    } else {
        L.radius = lightFloatInput(l, l.radius, "inputs:radius", 0.5f) * (sx + sy + sz) / 3.0f;
        L.area   = 4.0f * glm::pi<float>() * L.radius * L.radius;
    }

    // UsdLuxShapingAPI: the cone (spot) is supported; focus and IES profiles are not.
    float coneAngle = 90.0f, softness = 0.0f;
    const bool cone = getRawProp(l.props, "inputs:shaping:cone:angle", coneAngle) ||
                      getRawProp(l.props, "shaping:cone:angle", coneAngle);
    if (!getRawProp(l.props, "inputs:shaping:cone:softness", softness))
        getRawProp(l.props, "shaping:cone:softness", softness);
    if (cone && coneAngle < 180.0f) {
        L.spot         = true;
        L.spotAxis     = L.normal;  // the light's local -Z
        L.coneAngleDeg = std::max(coneAngle, 0.0f);
        L.coneSoftness = std::clamp(softness, 0.0f, 1.0f);
    }
    for (const char* unsupported : {"inputs:shaping:focus", "inputs:shaping:ies:file", "shaping:focus", "shaping:ies:file"})
        if (l.props.count(unsupported))
            info.lightWarn += path + ": " + unsupported + " (UsdLuxShapingAPI) is not supported (ignored)\n";

    if constexpr (std::is_same_v<LightT, tu::SphereLight>) {
        if (L.radius <= 1e-6f) {
            // Delta point light (treatAsPoint, or radius 0), radiant intensity I = flux / 4 pi.
            // With normalize a sphere's flux is pi * intensity whatever its radius, so
            // I = emission / 4 - how Blender writes a point / spot light of P watts
            // (intensity = P / pi).  Without normalize a zero-radius sphere would emit nothing,
            // which an exporter never means: the normalized reading is used then too.
            L.type     = LocalLight::Point;
            L.radius   = 0.0f;
            L.area     = 0.0f;
            L.radiance = emission * 0.25f;
            if (!normalize)
                info.lightWarn += path + ": zero-radius SphereLight without normalize - intensity read as if normalized\n";
            if (L.power() > 0.0f) info.local.push_back(L);
            return;
        }
    }
    L.area     = std::max(L.area, 1e-10f);
    L.radiance = normalize ? emission / L.area : emission;
    if (L.power() > 0.0f) info.local.push_back(L);
}

void walkXformNodes(const ty::XformNode& xn, StageInfo& info) {
    if (xn.prim) {
        const std::string path = xn.absolute_path.full_path_name();
        const glm::mat4   world = toGlm(xn.get_world_matrix());
        info.parentWorld[path] = toGlm(xn.get_parent_world_matrix());
        info.worldByPath[path] = world;
        static const bool debug = std::getenv("GPT_USD_DEBUG") != nullptr;
        if (debug) std::printf("  [usd] %-50s type=%s\n", path.c_str(), xn.prim->type_name().c_str());

        if (const auto* dl = xn.prim->as<tu::DomeLight>()) {
            if (!info.dome.found) {
                DomeInfo& d = info.dome;
                d.found = true;
                d.world = world;
                getFallback(dl->intensity, d.intensity);
                getFallback(dl->exposure, d.exposure);
                tu::value::color3f c{};
                c[0] = c[1] = c[2] = 1.0f;
                getFallback(dl->color, c);
                d.color = glm::vec3(c[0], c[1], c[2]);
                if (dl->file.authored()) {
                    if (auto ap = dl->file.get_value()) {
                        tu::value::AssetPath asset;
                        if (ap.value().get(kTime, &asset)) d.file = asset.GetAssetPath();
                    }
                }
                if (d.file.empty()) {
                    tu::value::AssetPath asset;
                    if (getRawProp(dl->props, "inputs:texture:file", asset)) d.file = asset.GetAssetPath();
                }
                if (!dl->exposure.authored()) getRawProp(dl->props, "inputs:exposure", d.exposure);
                if (!dl->intensity.authored()) getRawProp(dl->props, "inputs:intensity", d.intensity);
                if (!dl->color.authored()) {
                    if (getRawProp(dl->props, "inputs:color", c)) d.color = glm::vec3(c[0], c[1], c[2]);
                }
                bool  useKelvin = false;
                float kelvin    = 6500.0f;
                getFallback(dl->enableColorTemperature, useKelvin);
                getFallback(dl->colorTemperature, kelvin);
                if (!dl->enableColorTemperature.authored()) getRawProp(dl->props, "inputs:enableColorTemperature", useKelvin);
                if (!dl->colorTemperature.authored()) getRawProp(dl->props, "inputs:colorTemperature", kelvin);
                if (useKelvin) d.color *= blackbodyRgb(kelvin);
            }
        } else if (const auto* gc = xn.prim->as<tu::GeomCamera>()) {
            CameraInfo c;
            c.name  = path.substr(path.find_last_of('/') + 1);
            c.world = world;
            getFallback(gc->focalLength, c.focalLength);
            getFallback(gc->verticalAperture, c.verticalAperture);
            tu::value::float2 clip{};
            clip[0] = c.znear;
            clip[1] = c.zfar;
            getFallback(gc->clippingRange, clip);
            c.znear = clip[0];
            c.zfar  = clip[1];
            if (!userExposure(gc->props, c.exposureEV)) {
                auto it = info.exposureByPath.find(path.substr(0, path.find_last_of('/')));
                if (it != info.exposureByPath.end()) c.exposureEV = it->second;
            }
            info.cameras.push_back(std::move(c));
        } else if (const auto* xf = xn.prim->as<tu::Xform>()) {
            float ev = 0.0f;
            if (userExposure(xf->props, ev)) info.exposureByPath[path] = ev;
        } else if (const auto* sl = xn.prim->as<tu::DistantLight>()) {
            DistantLight L;
            getFallback(sl->intensity, L.intensity);
            getFallback(sl->exposure, L.exposure);
            getFallback(sl->angle, L.angleDeg);
            if (!sl->intensity.authored()) getRawProp(sl->props, "inputs:intensity", L.intensity);
            if (!sl->exposure.authored()) getRawProp(sl->props, "inputs:exposure", L.exposure);
            if (!sl->angle.authored()) getRawProp(sl->props, "inputs:angle", L.angleDeg);
            // color * blackbody (colorTemperature) * intensity * 2^exposure, as irradiance.
            L.color     = lightEmission(*sl);
            L.intensity = 1.0f;
            L.exposure  = 0.0f;
            // Distant lights emit along their local -Z; store the direction towards the light.
            L.direction = glm::normalize(glm::mat3(world) * glm::vec3(0, 0, 1));
            if (std::getenv("GPT_USD_DEBUG"))
                std::printf("  [usd] DistantLight %s dir(stage)=(%.3f %.3f %.3f) E=%.3f angle=%.2f\n", path.c_str(),
                            L.direction.x, L.direction.y, L.direction.z, L.intensity * std::exp2(L.exposure), L.angleDeg);
            info.distant.push_back(L);
        } else if (const auto* rl = xn.prim->as<tu::RectLight>()) {
            addLocalLight(*rl, LocalLight::Rect, path, world, info);
        } else if (const auto* sp = xn.prim->as<tu::SphereLight>()) {
            addLocalLight(*sp, LocalLight::Sphere, path, world, info);
        } else if (const auto* dk = xn.prim->as<tu::DiskLight>()) {
            addLocalLight(*dk, LocalLight::Disk, path, world, info);
        } else if (xn.prim->as<tu::CylinderLight>()) {
            info.lightWarn += "CylinderLight " + path + " is not supported (skipped)\n";
        } else if (const auto* pi = xn.prim->as<tu::PointInstancer>()) {
            PointInstancerInfo P;
            P.path  = path;
            P.world = world;
            if (pi->prototypes && pi->prototypes.value().has_value()) {
                const tu::Relationship& rel = pi->prototypes.value();
                if (rel.is_path()) P.prototypes.push_back(rel.targetPath.full_path_name());
                for (const auto& tp : rel.targetPathVector) P.prototypes.push_back(tp.full_path_name());
            }
            auto getArr = [](const auto& attr, auto& out) {
                if (!attr.authored()) return;
                if (auto v = attr.get_value()) v.value().get(kTime, &out);
            };
            std::vector<int32_t> idx;
            std::vector<tu::value::point3f> pos;
            std::vector<tu::value::quath> ori;
            std::vector<tu::value::float3> scl;
            getArr(pi->protoIndices, idx);
            getArr(pi->positions, pos);
            getArr(pi->orientations, ori);
            getArr(pi->scales, scl);
            P.protoIndices = idx;
            for (const auto& p : pos) P.positions.emplace_back(p[0], p[1], p[2]);
            for (const auto& q : ori)
                P.orientations.emplace_back(tu::value::half_to_float(q.real), tu::value::half_to_float(q.imag[0]),
                                            tu::value::half_to_float(q.imag[1]), tu::value::half_to_float(q.imag[2]));
            for (const auto& s : scl) P.scales.emplace_back(s[0], s[1], s[2]);
            if (!P.prototypes.empty() && !P.protoIndices.empty()) info.instancers.push_back(std::move(P));
        }
    }
    for (const auto& c : xn.children) walkXformNodes(c, info);
}

// TinyUSDZ v0.9.x composition does not reconstruct PointInstancer prims, so read
// them straight from the composed layer's PrimSpecs.
void scanPointInstancerSpecs(const tu::PrimSpec& ps, const std::string& parentPath, StageInfo& info) {
    const std::string path = parentPath + "/" + ps.name();
    if (ps.typeName() == "PointInstancer") {
        PointInstancerInfo P;
        P.path = path;
        const auto& props = ps.props();
        if (auto it = props.find("prototypes"); it != props.end() && it->second.is_relationship()) {
            const tu::Relationship& rel = it->second.get_relationship();
            if (rel.is_path()) P.prototypes.push_back(rel.targetPath.full_path_name());
            for (const auto& tp : rel.targetPathVector) P.prototypes.push_back(tp.full_path_name());
        }
        auto attr = [&](const char* name, auto& out) {
            auto it = props.find(name);
            if (it != props.end() && it->second.is_attribute()) it->second.get_attribute().get_value(&out);
        };
        std::vector<int32_t> idx;
        std::vector<tu::value::point3f> pos;
        std::vector<tu::value::quath> ori;
        std::vector<tu::value::float3> scl;
        attr("protoIndices", idx);
        attr("positions", pos);
        attr("orientations", ori);
        attr("scales", scl);
        P.protoIndices = idx;
        for (const auto& p : pos) P.positions.emplace_back(p[0], p[1], p[2]);
        for (const auto& q : ori)
            P.orientations.emplace_back(tu::value::half_to_float(q.real), tu::value::half_to_float(q.imag[0]),
                                        tu::value::half_to_float(q.imag[1]), tu::value::half_to_float(q.imag[2]));
        for (const auto& sc : scl) P.scales.emplace_back(sc[0], sc[1], sc[2]);
        // World transform: the instancer prim if it survived composition, otherwise the
        // world matrix of the parent of its first prototype (prototypes live under the instancer).
        if (auto w = info.worldByPath.find(path); w != info.worldByPath.end()) {
            P.world = w->second;
        } else if (!P.prototypes.empty()) {
            if (auto pp = info.parentWorld.find(P.prototypes.front()); pp != info.parentWorld.end()) P.world = pp->second;
        }
        const bool known = std::any_of(info.instancers.begin(), info.instancers.end(),
                                       [&](const PointInstancerInfo& e) { return e.path == path; });
        if (!known && !P.prototypes.empty() && !P.protoIndices.empty()) info.instancers.push_back(std::move(P));
    }
    for (const auto& c : ps.children()) scanPointInstancerSpecs(c, path, info);
}

struct MeshPlacement {
    int         tydraMesh;
    glm::mat4   world;
    std::string path;
};

void collectMeshNodes(const ty::Node& n, std::vector<MeshPlacement>& out, std::vector<std::pair<int, glm::mat4>>& cams) {
    if (n.nodeType == ty::NodeType::Mesh && n.id >= 0) out.push_back({n.id, toGlm(n.global_matrix), n.abs_path});
    if (n.nodeType == ty::NodeType::Camera && n.id >= 0) cams.emplace_back(n.id, toGlm(n.global_matrix));
    for (const auto& c : n.children) collectMeshNodes(c, out, cams);
}

// ---------------------------------------------------------------------------
//  Materials & textures
// ---------------------------------------------------------------------------
struct TextureCache {
    std::map<std::pair<std::string, bool>, std::pair<int, int>> byKey;  // -> (image index, source channels)
};

using TextureKey = std::pair<std::string, bool>;  // (resolved file, sRGB)

std::string resolveAssetPath(const std::string& asset, const std::string& baseDir);

// Tydra texture loader callback that reads nothing (textures are decoded later with
// OpenImageIO).  Tydra then records the unresolved asset path in TextureImage.
bool skipTextureLoad(const tu::value::AssetPath&, const tu::AssetInfo&, const tu::AssetResolutionResolver&,
                     ty::TextureImage*, std::vector<uint8_t>*, void*, std::string*, std::string*) {
    return true;
}

class MaterialBuilder {
public:
    // planOnly: only record which textures are used (header query, nothing is loaded).
    MaterialBuilder(const ty::RenderScene& rs, Scene& scene, const UsdLoadOptions& opt, PinnedStaging& staging,
                    std::string& warn, const std::string& baseDir, bool planOnly = false)
        : rs_(rs), scene_(scene), opt_(opt), staging_(staging), warn_(warn), baseDir_(baseDir), planOnly_(planOnly) {}

    void setCaps(int textureCap, int previewCap) {
        textureCap_ = textureCap;
        previewCap_ = previewCap;
    }
    const std::map<TextureKey, TextureInfo>& plannedTextures() const { return plan_; }

    // Register a texture decoded ahead of time (parallel preload): (scene image index, source channels).
    void addPreloaded(const TextureKey& key, int imageIndex, int sourceChannels) {
        cache_.byKey[key] = {imageIndex, sourceChannels};
    }

    // Resolve a Tydra asset path (unresolved when texture loading is skipped) against the
    // USD file's directory; "" if the file does not exist.  Cached per asset string.
    const std::string& resolveTexturePath(const std::string& asset) {
        auto it = resolved_.find(asset);
        if (it != resolved_.end()) return it->second;
        std::string file;
        if (!asset.empty()) {
            if (fs::exists(fromUtf8(asset))) file = asset;
            else {
                const std::string r = resolveAssetPath(asset, baseDir_);
                if (fs::exists(fromUtf8(r))) file = r;
            }
        }
        return resolved_.emplace(asset, file).first->second;
    }

    TextureSlot slot(int textureId, bool colorData, bool isNormal, bool scalar) {
        TextureSlot s;
        if (textureId < 0 || size_t(textureId) >= rs_.textures.size()) return s;
        const ty::UVTexture& t = rs_.textures[size_t(textureId)];
        if (t.texture_image_id < 0 || size_t(t.texture_image_id) >= rs_.images.size()) return s;
        const ty::TextureImage& ti = rs_.images[size_t(t.texture_image_id)];
        const std::string& file = resolveTexturePath(ti.asset_identifier);
        if (file.empty()) {
            if (!planOnly_) warn_ += "texture not found: '" + ti.asset_identifier + "' (" + t.abs_path + ")\n";
            return s;
        }
        const bool srgb = colorData && ti.usdColorSpace != ty::ColorSpace::Raw &&
                          ti.usdColorSpace != ty::ColorSpace::Lin_sRGB;
        int srcCh = 4;
        const int img = loadImage(file, srgb, srcCh);
        if (img < 0) return s;

        s.image = img;
        int ch = -1;
        switch (t.connectedOutputChannel) {
            case ty::UVTexture::Channel::R: ch = 0; break;
            case ty::UVTexture::Channel::G: ch = 1; break;
            case ty::UVTexture::Channel::B: ch = 2; break;
            case ty::UVTexture::Channel::A: ch = 3; break;
            default: ch = -1; break;
        }
        if (scalar && ch < 0) ch = 0;
        // Remap to the channel layout stored on the GPU.
        if (srcCh == 1) ch = (ch < 0 ? -1 : 0);
        else if (srcCh == 2 && ch >= 0) ch = (ch == 3 ? 1 : 0);
        // Grey(+alpha) expanded to RGBA (8/16-bit colour textures; HDR sources stay linear and unexpanded).
        const bool expanded = scene_.images[size_t(img)]->gpuChannels == 4 && srcCh <= 2;
        if (expanded && ch >= 0) ch = (ch == 1 || ch == 3) ? 3 : 0;
        s.channel = ch;

        s.scale = glm::vec4(t.scale[0], t.scale[1], t.scale[2], t.scale[3]);
        s.bias  = glm::vec4(t.bias[0], t.bias[1], t.bias[2], t.bias[3]);
        if (isNormal && s.scale == glm::vec4(1.0f) && s.bias == glm::vec4(0.0f)) {
            // Un-biased normal map: map [0,1] -> [-1,1].
            s.scale = glm::vec4(2.0f, 2.0f, 2.0f, 1.0f);
            s.bias  = glm::vec4(-1.0f, -1.0f, -1.0f, 0.0f);
        }
        if (t.has_transform2d) {
            const float r  = glm::radians(t.tx_rotation);
            const float cr = std::cos(r), sr = std::sin(r);
            const float sx = t.tx_scale[0], sy = t.tx_scale[1];
            s.uvRow0 = glm::vec3(sx * cr, -sy * sr, t.tx_translation[0]);
            s.uvRow1 = glm::vec3(sx * sr, sy * cr, t.tx_translation[1]);
        }
        return s;
    }

    Material build(const ty::RenderMaterial& rm) {
        Material m;
        m.name = rm.name;
        m.path = rm.abs_path;
        const ty::PreviewSurfaceShader& sh = rm.surfaceShader;
        auto v3 = [](const ty::vec3& v) { return glm::vec3(v[0], v[1], v[2]); };

        m.baseColor          = v3(sh.diffuseColor.value);
        m.emissive           = v3(sh.emissiveColor.value);
        m.metallic           = sh.metallic.value;
        m.roughness          = sh.roughness.value;
        m.ior                = sh.ior.value > 0.0f ? sh.ior.value : 1.5f;
        m.opacity            = sh.opacity.value;
        m.opacityThreshold   = sh.opacityThreshold.value;
        m.clearcoat          = sh.clearcoat.value;
        m.clearcoatRoughness = sh.clearcoatRoughness.value;

        m.baseColorTex = slot(sh.diffuseColor.texture_id, true, false, false);
        m.emissiveTex  = slot(sh.emissiveColor.texture_id, true, false, false);
        m.metallicTex  = slot(sh.metallic.texture_id, false, false, true);
        m.roughnessTex = slot(sh.roughness.texture_id, false, false, true);
        m.opacityTex   = slot(sh.opacity.texture_id, false, false, true);
        m.clearcoatTex = slot(sh.clearcoat.texture_id, false, false, true);
        m.normalTex    = slot(sh.normal.texture_id, false, true, false);
        if (m.baseColorTex.valid()) m.baseColor = glm::vec3(1.0f);  // texture overrides the fallback value
        if (m.emissiveTex.valid() && m.emissive == glm::vec3(0.0f)) m.emissive = glm::vec3(1.0f);

        classifyOpacity(m);
        return m;
    }

private:
    // UsdPreviewSurface opacity -> alpha cut-out / stochastic alpha / transmission.
    // Purely data driven (no material names):
    //   * An opacity texture whose (scaled) value is constant over the image - e.g. an
    //     exporter's constant-alpha RGBA "glass" texture - is replaced by that constant.
    //   * A varying opacity texture is alpha (presence): a hard cut-out at
    //     opacityThreshold when that is > 0 (USD semantics), otherwise stochastic alpha.
    //   * A constant opacity < 1 is transmission (= 1 - opacity), shaped by ior and
    //     roughness.  Whether it is thin or solid is decided later per piece of geometry.
    void classifyOpacity(Material& m) const {
        float op = m.opacity;
        bool  varying = false;
        if (m.opacityTex.valid()) {
            const GpuImage& img = *scene_.images[size_t(m.opacityTex.image)];
            const int   c     = std::clamp(m.opacityTex.channel < 0 ? 0 : m.opacityTex.channel, 0, 3);
            const float scale = m.opacityTex.scale[c], bias = m.opacityTex.bias[c];
            const float lo = img.channelMin[c] * scale + bias, hi = img.channelMax[c] * scale + bias;
            if (std::abs(hi - lo) <= kConstantAlphaRange) {
                op           = std::clamp(img.channelMean[c] * scale + bias, 0.0f, 1.0f);
                m.opacityTex = TextureSlot{};
            } else {
                varying = true;
            }
        }
        m.opacity = op;
        if (varying) {
            if (m.opacityThreshold > 0.0f) {
                m.alphaCutout = true;
                ++scene_.stats.cutoutAlphaMaterials;
            } else {
                m.alphaStochastic = true;
                ++scene_.stats.stochasticAlphaMaterials;
            }
        } else if (m.opacityThreshold > 0.0f && op < m.opacityThreshold) {
            m.alphaCutout = true;  // constant opacity below the threshold: fully cut away
        } else if (op < 0.999f) {
            m.transmission          = std::clamp(1.0f - op, 0.0f, 1.0f);
            m.thinTransmissive      = true;  // until the per-piece test decides
            m.transmissiveCandidate = true;
        }
    }

    // An opacity texture whose values span at most this range counts as constant.
    static constexpr float kConstantAlphaRange = 1.0f / 64.0f;

    int loadImage(const std::string& file, bool srgb, int& srcCh) {
        const auto key = std::make_pair(file, srgb);
        if (planOnly_) {
            if (!plan_.count(key)) {
                TextureInfo info;
                std::string err;
                if (queryTextureInfo(file, srgb, info, err)) plan_[key] = info;
            }
            return -1;
        }
        if (auto it = cache_.byKey.find(key); it != cache_.byKey.end()) {
            srcCh = it->second.second;
            return it->second.first;
        }
        std::string err;
        auto img = loadTextureImage(file, srgb, textureCap_, previewCap_, staging_, srcCh, err);
        int index = -1;
        if (img) {
            index = int(scene_.images.size());
            scene_.stats.textureBytes += img->gpuBytes;
            scene_.stats.previewBytes += size_t(img->previewWidth) * img->previewHeight * 4 * 4 / 3;
            if (img->width != img->sourceWidth || img->height != img->sourceHeight) ++scene_.stats.texturesDownsized;
            scene_.images.push_back(std::move(img));
        } else {
            warn_ += err + "\n";
        }
        cache_.byKey[key] = {index, srcCh};
        return index;
    }

    const ty::RenderScene& rs_;
    Scene&                 scene_;
    const UsdLoadOptions&  opt_;
    PinnedStaging&         staging_;
    std::string&           warn_;
    std::string            baseDir_;
    TextureCache           cache_;
    std::unordered_map<std::string, std::string> resolved_;
    bool                   planOnly_   = false;
    int                    textureCap_ = 0;     // 0 = full resolution
    int                    previewCap_ = 1024;
    std::map<TextureKey, TextureInfo> plan_;
};

// ---------------------------------------------------------------------------
//  VRAM texture budget: choose the largest power-of-two resolution caps that keep
//  the path-tracer textures and the GL previews inside a share of the GPU's VRAM.
// ---------------------------------------------------------------------------
struct TextureBudgetPlan {
    size_t vramTotal = 0, vramFree = 0;
    size_t budget = 0, previewBudget = 0;
    size_t fullBytes = 0, cappedBytes = 0, previewBytes = 0;
    int    textureCap = 0;   // 0 = full resolution
    int    previewCap = 1024;
    bool   forced = false;
};

TextureBudgetPlan planTextureBudget(const std::map<TextureKey, TextureInfo>& textures, const UsdLoadOptions& opt) {
    TextureBudgetPlan plan;
    cudaMemGetInfo(&plan.vramFree, &plan.vramTotal);
    constexpr size_t kMB = size_t(1) << 20;
    if (opt.textureBudgetMB > 0) {
        plan.budget = opt.textureBudgetMB * kMB;
    } else {
        // Share of total VRAM, but never more than what is free minus room for geometry,
        // BVHs, frame buffers and the denoiser.
        const size_t share   = size_t(double(plan.vramTotal) * UsdLoadOptions::kTextureVramShare);
        const size_t reserve = size_t(2048) * kMB;
        const size_t freeCap = plan.vramFree > reserve ? plan.vramFree - reserve : plan.vramFree / 2;
        plan.budget = std::max(std::min(share, freeCap), size_t(256) * kMB);
    }
    plan.previewBudget = std::max(size_t(double(plan.vramTotal) * UsdLoadOptions::kPreviewVramShare), size_t(64) * kMB);

    auto bytesAtCap = [&](int cap) {
        size_t total = 0;
        for (const auto& kv : textures) {
            int w = 0, h = 0;
            downscaledSize(kv.second.width, kv.second.height, cap, w, h);
            total += kv.second.bytesAt(w, h);
        }
        return total;
    };
    plan.fullBytes = bytesAtCap(0);
    if (opt.maxTextureSize > 0) {
        plan.forced     = true;
        plan.textureCap = opt.maxTextureSize;
    } else {
        static const int kCaps[] = {0, 16384, 8192, 4096, 2048, 1024, 512, 256, 128};
        plan.textureCap = 128;
        for (int cap : kCaps) {
            if (bytesAtCap(cap) <= plan.budget) {
                plan.textureCap = cap;
                break;
            }
        }
    }
    plan.cappedBytes = bytesAtCap(plan.textureCap);

    // GL previews are built from the (already capped) path-tracer textures.
    auto previewBytesAt = [&](int pcap) {
        size_t total = 0;
        for (const auto& kv : textures) {
            int w = 0, h = 0, pw = 0, ph = 0;
            downscaledSize(kv.second.width, kv.second.height, plan.textureCap, w, h);
            previewSize(w, h, pcap, pw, ph);
            total += size_t(pw) * ph * 4 * 4 / 3;  // RGBA8 + mip chain
        }
        return total;
    };
    plan.previewCap = 64;
    for (int pcap : {1024, 512, 256, 128, 64}) {
        if (pcap > opt.previewMaxSize) continue;
        if (previewBytesAt(pcap) <= plan.previewBudget) {
            plan.previewCap = pcap;
            break;
        }
    }
    plan.previewBytes = previewBytesAt(plan.previewCap);
    return plan;
}

// ---------------------------------------------------------------------------
//  Parallel texture decode: OpenImageIO decode + downscale + preview + CUDA upload,
//  one texture per task.  OIIO ImageInputs and the CUDA runtime are thread safe.
// ---------------------------------------------------------------------------
struct DecodedTexture {
    std::unique_ptr<GpuImage> image;
    int                       sourceChannels = 4;
    std::string               error;
};

// Up to 8 threads: decoding is CPU bound, and each thread holds one full-resolution
// image in its scratch buffer (up to ~128 MB for a 16-bit 4K RGBA texture).
unsigned textureDecodeThreads(size_t count) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    return unsigned(std::max<size_t>(1, std::min<size_t>({size_t(hw), size_t(8), count})));
}

// onDone(i) is called (from any of the threads) after texture i is decoded.
std::vector<DecodedTexture> decodeTexturesParallel(const std::vector<TextureKey>& keys, int textureCap,
                                                   int previewCap, unsigned threads,
                                                   const std::function<void(size_t)>& onDone) {
    std::vector<DecodedTexture> results(keys.size());
    int device = 0;
    cudaGetDevice(&device);
    std::atomic<size_t> next{0};
    auto worker = [&]() {
        cudaSetDevice(device);  // the CUDA device is per host thread
        PinnedStaging scratch(/*pinned*/ false);
        for (size_t i = next.fetch_add(1); i < keys.size(); i = next.fetch_add(1)) {
            DecodedTexture& r = results[i];
            try {
                r.image = loadTextureImage(keys[i].first, keys[i].second, textureCap, previewCap, scratch,
                                           r.sourceChannels, r.error);
            } catch (const std::exception& e) {
                r.image.reset();
                r.error = std::string("texture '") + keys[i].first + "': " + e.what();
            }
            if (onDone) onDone(i);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();  // the calling thread works too
    for (auto& th : pool) th.join();
    return results;
}

// Collapse repeated warning lines (Tydra can emit millions of identical ones).
void printWarningSummary(const std::string& warn) {
    std::vector<std::string> order;
    std::unordered_map<std::string, size_t> counts;
    size_t start = 0;
    while (start < warn.size()) {
        size_t end = warn.find('\n', start);
        if (end == std::string::npos) end = warn.size();
        std::string line = warn.substr(start, end - start);
        start = end + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (counts[line]++ == 0) order.push_back(line);
    }
    if (order.empty()) return;
    constexpr size_t kMaxDistinct = 25;
    size_t total = 0;
    for (const auto& kv : counts) total += kv.second;
    std::printf("USD warnings (%zu total, %zu distinct):\n", total, order.size());
    for (size_t i = 0; i < order.size() && i < kMaxDistinct; ++i) {
        const size_t n = counts[order[i]];
        if (n > 1) std::printf("  [x%zu] %s\n", n, order[i].c_str());
        else std::printf("  %s\n", order[i].c_str());
    }
    if (order.size() > kMaxDistinct) std::printf("  ... and %zu more distinct warnings\n", order.size() - kMaxDistinct);
}

std::string resolveAssetPath(const std::string& asset, const std::string& baseDir) {
    if (asset.empty()) return {};
    fs::path p = fromUtf8(asset);
    if (p.is_relative()) p = fromUtf8(baseDir) / p;
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(p, ec);
    return toUtf8(ec ? p : canon);
}

}  // namespace

// ===========================================================================
bool setupEnvironment(Scene& scene, const std::string& envPath, std::string& err) {
    EnvironmentLight& env = scene.env;
    env.releaseDevice();
    PinnedStaging staging;
    const float* pixels = nullptr;
    int W = 0, H = 0;
    std::vector<float> procedural;

    if (!envPath.empty()) {
        env.image = loadEnvironmentImage(envPath, staging, &pixels, err);
        if (!env.image) return false;
        W = env.image->width;
        H = env.image->height;
        env.path = envPath;
        env.procedural = false;
    } else {
        // Clear sky + sun.  If the stage has a distant light the sky carries no sun disc.
        glm::vec3 sunDir = glm::normalize(glm::vec3(0.45f, 0.75f, 0.35f));
        float sunRad = 8000.0f;
        if (!scene.distantLights.empty()) sunRad = 0.0f;
        // The procedural sky lives in dome-local space; express the sun direction there.
        sunDir = glm::normalize(glm::transpose(env.localToWorld) * sunDir);
        W = 2048;
        H = 1024;
        procedural = makeProceduralSky(W, H, sunDir, sunRad);
        pixels = procedural.data();
        env.image = createFloatImage(pixels, W, H, "<procedural sky>");
        env.path = "<procedural sky>";
        env.procedural = true;
    }
    buildEnvironmentCdf(pixels, W, H, env);
    computeEnvironmentStats(pixels, W, H, env);
    env.valid = true;
    return true;
}

bool loadUsdScene(const std::string& path, const UsdLoadOptions& opt, Scene& scene, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    scene.sourcePath = path;
    std::string warn;

    // ---- 1. Stage + composition ------------------------------------------------
    tu::Stage stage;
    tu::Layer composedLayer;
    PhaseTimer timer;
    timer.progress = opt.progress;
    timer.barBegin = opt.progressBegin;
    timer.barEnd   = opt.progressEnd;
    g_tinyusdzProgress          = {};
    g_tinyusdzProgress.progress = opt.progress;
    gpt_tinyusdz_progress_hook  = opt.progress ? &gptTinyusdzProgress : nullptr;
    struct HookReset {
        ~HookReset() {
            gpt_tinyusdz_progress_hook  = nullptr;
            g_tinyusdzProgress.progress = nullptr;
        }
    } hookReset;
    if (!loadComposedStage(path, stage, composedLayer, warn, err, timer)) {
        err = "TinyUSDZ failed to load '" + path + "':\n" + err;
        return false;
    }
    const std::string baseDir = tu::io::GetBaseDir(path);

    // ---- 2. Tydra render scene (triangulated, single-indexed meshes) -------------
    timer.next("Tydra RenderScene conversion", "Converting meshes and materials (Tydra)", 0.56f);
    ty::RenderScene rs;
    {
        struct Counter {
            static unsigned long long prims(const tu::Prim& p) {
                unsigned long long n = 1;
                for (const auto& c : p.children()) n += prims(c);
                return n;
            }
        };
        g_tinyusdzProgress.tydraVisited = 0;
        g_tinyusdzProgress.tydraTotal   = 0;
        for (const auto& root : stage.root_prims()) g_tinyusdzProgress.tydraTotal += Counter::prims(root);
        ty::RenderSceneConverterEnv cenv(stage);
        cenv.mesh_config.triangulate                    = true;
        cenv.mesh_config.build_vertex_indices           = true;
        cenv.mesh_config.compute_normals                = true;
        cenv.mesh_config.compute_tangents_and_binormals = false;
        // OpenImageIO decodes the textures later.  With load_texture_assets = false Tydra
        // would still read every texture file into memory (RawAssetRead) only for us to
        // discard it, so instead install a loader callback that touches nothing.
        cenv.scene_config.load_texture_assets                   = true;
        cenv.material_config.texture_image_loader_function      = &skipTextureLoad;
        cenv.material_config.texture_image_loader_function_userdata = nullptr;
        cenv.material_config.preserve_texel_bitdepth    = true;
        cenv.material_config.allow_texture_load_failure = true;
        cenv.material_config.allow_missing_asset        = true;
        cenv.usd_filename = path;
        cenv.set_search_paths({baseDir});
        ty::RenderSceneConverter conv;
        if (!conv.ConvertToRenderScene(cenv, &rs)) {
            err = "Tydra RenderScene conversion failed:\n" + conv.GetError();
            return false;
        }
        if (!conv.GetWarning().empty()) warn += conv.GetWarning();
        rs.buffers.clear();  // raw texture file bytes - we re-read with OpenImageIO
        rs.buffers.shrink_to_fit();
    }
    scene.metersPerUnit    = stage.metas().metersPerUnit.get_value();
    scene.convertedFromZUp = stage.metas().upAxis.get_value() == tu::Axis::Z;
    scene.stats.meshPrimsInUsd = rs.meshes.size();

    // ---- 3. Materials + textures ----------------------------------------------------
    PinnedStaging staging;
    TextureBudgetPlan budget;
    std::map<TextureKey, TextureInfo> plannedTextures;
    {
        // Pass 1: find every texture the materials use and read just the image headers.
        timer.next("texture plan (image headers)", "Reading texture headers", 0.02f);
        MaterialBuilder planner(rs, scene, opt, staging, warn, baseDir, /*planOnly*/ true);
        for (size_t i = 0; i < rs.materials.size(); ++i) {
            timer.update(i, rs.materials.size(), [&] {
                return "Material " + std::to_string(i + 1) + " / " + std::to_string(rs.materials.size()) + ": " +
                       rs.materials[i].name;
            });
            planner.build(rs.materials[i]);
        }
        plannedTextures = planner.plannedTextures();
        budget = planTextureBudget(plannedTextures, opt);
        if (opt.verbose) {
            constexpr double GB = 1024.0 * 1024.0 * 1024.0;
            std::printf("Texture budget: %.1f GB VRAM total (%.1f GB free)%s\n", budget.vramTotal / GB,
                        budget.vramFree / GB, opt.textureBudgetMB ? " - budget set on the command line" : "");
            std::printf("  path tracer: %zu textures, %.2f GB at full resolution, budget %.2f GB -> %s (%.2f GB)\n",
                        planner.plannedTextures().size(), budget.fullBytes / GB, budget.budget / GB,
                        budget.textureCap == 0 ? std::string("full resolution").c_str()
                                               : (std::string("max ") + std::to_string(budget.textureCap) + " px" +
                                                  (budget.forced ? " (forced)" : "")).c_str(),
                        budget.cappedBytes / GB);
            std::printf("  rasterizer : previews max %d px (%.2f GB, budget %.2f GB)\n", budget.previewCap,
                        budget.previewBytes / GB, budget.previewBudget / GB);
        }
        scene.stats.textureCap = budget.textureCap;
        scene.stats.previewCap = budget.previewCap;
        scene.stats.textureBytesFullRes = budget.fullBytes;
    }
    // Pass 2: decode + upload all planned textures in parallel at the planned resolution.
    MaterialBuilder mb(rs, scene, opt, staging, warn, baseDir);
    mb.setCaps(budget.textureCap, budget.previewCap);
    {
        std::vector<TextureKey> keys;
        keys.reserve(plannedTextures.size());
        for (const auto& kv : plannedTextures) keys.push_back(kv.first);
        // Largest first, so the long decodes don't end up last on one thread.
        std::sort(keys.begin(), keys.end(), [&](const TextureKey& a, const TextureKey& b) {
            const TextureInfo& ia = plannedTextures.at(a);
            const TextureInfo& ib = plannedTextures.at(b);
            return ia.bytesAt(ia.width, ia.height) > ib.bytesAt(ib.width, ib.height);
        });
        const unsigned threads = textureDecodeThreads(keys.size());
        timer.next("texture decode/upload (" + std::to_string(threads) + " threads)",
                   "Decoding and uploading textures (" + std::to_string(threads) + " threads)", 0.11f);
        std::atomic<size_t> texturesDone{0};
        auto decoded = decodeTexturesParallel(keys, budget.textureCap, budget.previewCap, threads, [&](size_t i) {
            const size_t done = ++texturesDone;
            timer.update(done, keys.size(), [&] {
                return "Texture " + std::to_string(done) + " / " + std::to_string(keys.size()) + ": " +
                       toUtf8(fromUtf8(keys[i].first).filename());
            });
        });
        // Keep the scene's image order deterministic (sorted by file), independent of thread timing.
        std::vector<size_t> order(keys.size());
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return keys[a] < keys[b]; });
        for (size_t i : order) {
            DecodedTexture& d = decoded[i];
            if (!d.image) {
                warn += d.error + "\n";
                continue;
            }
            const int index = int(scene.images.size());
            scene.stats.textureBytes += d.image->gpuBytes;
            scene.stats.previewBytes += size_t(d.image->previewWidth) * d.image->previewHeight * 4 * 4 / 3;
            if (d.image->width != d.image->sourceWidth || d.image->height != d.image->sourceHeight)
                ++scene.stats.texturesDownsized;
            scene.images.push_back(std::move(d.image));
            mb.addPreloaded(keys[i], index, d.sourceChannels);
        }
    }
    timer.next("materials", "Building materials");
    std::vector<uint32_t> materialRemap(rs.materials.size());
    for (size_t i = 0; i < rs.materials.size(); ++i) {
        materialRemap[i] = uint32_t(scene.materials.size());
        scene.materials.push_back(mb.build(rs.materials[i]));
    }
    const uint32_t defaultMaterial = uint32_t(scene.materials.size());
    {
        Material def;
        def.name      = "<default>";
        def.baseColor = glm::vec3(0.6f);
        def.roughness = 0.6f;
        scene.materials.push_back(def);
    }

    // ---- 4. Lights, cameras and point instancers from the Xform hierarchy -------
    timer.next("xform hierarchy / lights", "Reading transforms, lights and cameras");
    StageInfo info;
    {
        ty::XformNode root;
        if (ty::BuildXformNodeFromStage(stage, &root)) walkXformNodes(root, info);
        for (const auto& kv : composedLayer.primspecs()) scanPointInstancerSpecs(kv.second, "", info);
    }

    // ---- 5. Meshes (de-duplicated by content => shared BLAS) ---------------------
    timer.next("mesh extraction + de-dup", "Extracting meshes and finding duplicates (instancing)", 0.04f);
    std::vector<int> tydraToMesh(rs.meshes.size(), -1);
    std::unordered_multimap<uint64_t, uint32_t> byHash;
    for (size_t i = 0; i < rs.meshes.size(); ++i) {
        timer.update(i, rs.meshes.size(), [&] {
            return "Mesh " + std::to_string(i + 1) + " / " + std::to_string(rs.meshes.size()) + ": " + rs.meshes[i].abs_path;
        });
        Mesh m;
        if (!extractMesh(rs.meshes[i], materialRemap, defaultMaterial, m, warn)) continue;
        int found = -1;
        auto range = byHash.equal_range(m.contentHash);
        for (auto it = range.first; it != range.second; ++it)
            if (sameMeshContent(scene.meshes[it->second], m)) { found = int(it->second); break; }
        if (found < 0) {
            found = int(scene.meshes.size());
            byHash.emplace(m.contentHash, uint32_t(found));
            scene.meshes.push_back(std::move(m));
        }
        tydraToMesh[i] = found;
    }

    // ---- 5b. Transmission: thin sheets vs. solid objects -------------------------------
    // Transmissive materials start out thin.  Each connected piece of transmissive
    // geometry (welded by position so UV/normal seams don't split it) is judged by its own
    // geometry: an OPEN surface (curtain, single plane) or a closed but FLAT piece (pane,
    // shelf, slab) stays thin; a CLOSED piece with volume (wine glass, bottle, sphere) gets
    // a solid copy of the material, which refracts light in and out.
    //
    // Closed pieces must be wound consistently with outward normals: solid refraction
    // tells entering from leaving by the facing, and a closed thin pane is evaluated only
    // on its entry face.  A consistently wound piece with negative signed volume is
    // inside-out and gets its winding flipped.  (Instance transforms need no care: the
    // device transforms geometric normals with the inverse transpose, which keeps an
    // outward normal outward even under a mirroring transform.)
    {
        // Material variants, created on demand: 0 = solid, 1 = closed thin pane.
        std::vector<std::array<int, 2>> variant(scene.materials.size(), {-1, -1});
        auto variantOf = [&](uint32_t mat, int kind) -> uint32_t {
            int v = variant[mat][size_t(kind)];
            if (v < 0) {
                Material vm              = scene.materials[mat];
                vm.transmissiveCandidate = false;
                if (kind == 0) {
                    vm.name             += " (solid)";
                    vm.thinTransmissive  = false;
                    vm.solidTransmissive = true;
                } else {
                    vm.name       += " (pane)";
                    vm.closedSheet = true;
                }
                v = int(scene.materials.size());
                scene.materials.push_back(vm);
                variant.push_back({-1, -1});
                variant[mat][size_t(kind)] = v;
            }
            return uint32_t(v);
        };
        static const bool debug = std::getenv("GPT_USD_DEBUG") != nullptr;
        for (Mesh& mesh : scene.meshes) {
            const uint32_t numTris = mesh.triangleCount();
            auto isCandidate = [&](uint32_t t) { return scene.materials[mesh.triMaterial[t]].transmissiveCandidate; };
            bool hasCandidate = false;
            for (const SubMesh& sm : mesh.subMeshes) hasCandidate |= scene.materials[sm.material].transmissiveCandidate;
            if (!hasCandidate) continue;

            // Weld vertices by exact position, then union-find over candidate triangles.
            std::vector<uint32_t> weld(mesh.positions.size());
            std::vector<glm::vec3> welded;
            {
                std::map<std::array<float, 3>, uint32_t> ids;
                for (size_t v = 0; v < mesh.positions.size(); ++v) {
                    const glm::vec3& p = mesh.positions[v];
                    auto [it, added] = ids.emplace(std::array<float, 3>{p.x, p.y, p.z}, uint32_t(welded.size()));
                    if (added) welded.push_back(p);
                    weld[v] = it->second;
                }
            }
            std::vector<uint32_t> parent(welded.size());
            std::iota(parent.begin(), parent.end(), 0u);
            auto find = [&](uint32_t a) {
                while (parent[a] != a) a = parent[a] = parent[parent[a]];
                return a;
            };
            auto unite = [&](uint32_t a, uint32_t b) { parent[find(a)] = find(b); };
            auto corner = [&](uint32_t t, int k) { return weld[mesh.indices[t * 3 + k]]; };
            for (uint32_t t = 0; t < numTris; ++t) {
                if (!isCandidate(t)) continue;
                unite(corner(t, 0), corner(t, 1));
                unite(corner(t, 0), corner(t, 2));
            }
            std::map<uint32_t, std::vector<uint32_t>> pieces;  // root -> triangles
            for (uint32_t t = 0; t < numTris; ++t)
                if (isCandidate(t)) pieces[find(corner(t, 0))].push_back(t);

            bool changed = false;
            for (const auto& [root, tris] : pieces) {
                // Closed   = every (welded) edge is shared by an even number of triangles.
                // Oriented = closed, and every edge is traversed equally often in both directions.
                std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, int>> edgeUse;  // uses, net direction
                std::vector<glm::vec3> pts;
                std::vector<char> seen(welded.size(), 0);
                for (uint32_t t : tris) {
                    for (int k = 0; k < 3; ++k) {
                        const uint32_t a = corner(t, k), b = corner(t, (k + 1) % 3);
                        if (a != b) {
                            auto& e = edgeUse[{std::min(a, b), std::max(a, b)}];
                            ++e.first;
                            e.second += a < b ? 1 : -1;
                        }
                        if (!seen[a]) { seen[a] = 1; pts.push_back(welded[a]); }
                    }
                }
                bool closed = true, oriented = true;
                for (const auto& [key, e] : edgeUse) {
                    closed   = closed && (e.first % 2) == 0;
                    oriented = oriented && e.second == 0;
                }
                oriented = oriented && closed;
                const float ratio = thicknessRatio(pts);
                bool solid = false;
                if (opt.transmissionMode == TransmissionMode::Solid) solid = true;
                else if (opt.transmissionMode == TransmissionMode::Auto) solid = closed && ratio >= kFlatRatio;

                // Signed volume (divergence theorem, relative to one vertex for precision).
                bool flipped = false;
                if (oriented) {
                    double vol = 0.0;
                    const glm::dvec3 o(pts.front());
                    for (uint32_t t : tris) {
                        const glm::dvec3 p0 = glm::dvec3(welded[corner(t, 0)]) - o;
                        const glm::dvec3 p1 = glm::dvec3(welded[corner(t, 1)]) - o;
                        const glm::dvec3 p2 = glm::dvec3(welded[corner(t, 2)]) - o;
                        vol += glm::dot(p0, glm::cross(p1, p2)) / 6.0;
                    }
                    if (vol < 0.0) {  // inside-out: flip the winding of the whole piece
                        for (uint32_t t : tris) std::swap(mesh.indices[t * 3 + 1], mesh.indices[t * 3 + 2]);
                        ++scene.stats.flippedPieces;
                        flipped = true;
                    }
                }
                const bool pane = !solid && oriented;
                if (debug)
                    std::printf("  [transmission] %-34s %-18s thickness %.3f -> %-5s%s (%zu tris, %s)\n",
                                scene.materials[mesh.triMaterial[tris.front()]].name.c_str(),
                                !closed ? "open" : (oriented ? "closed" : "closed, unoriented"), ratio,
                                solid ? "solid" : (pane ? "pane" : "thin"), flipped ? " [winding flipped]" : "",
                                tris.size(), mesh.name.c_str());
                if (solid) {
                    ++scene.stats.solidTransmissivePieces;
                } else {
                    ++scene.stats.thinTransmissivePieces;
                    if (pane) ++scene.stats.closedSheetPieces;
                }
                if (solid || pane) {
                    for (uint32_t t : tris) mesh.triMaterial[t] = variantOf(mesh.triMaterial[t], solid ? 0 : 1);
                    changed = true;
                }
                changed = changed || flipped;
            }
            if (changed) sortTrianglesByMaterial(mesh);
        }
    }

    std::vector<MeshPlacement>               placements;
    std::vector<std::pair<int, glm::mat4>>   cameras;
    for (const auto& n : rs.nodes) collectMeshNodes(n, placements, cameras);

    // Point-instancer prototypes are not rendered in place.
    std::vector<std::string> protoPaths;
    for (const auto& pi : info.instancers) protoPaths.insert(protoPaths.end(), pi.prototypes.begin(), pi.prototypes.end());
    auto prototypeOf = [&](const std::string& p) -> int {
        for (size_t i = 0; i < protoPaths.size(); ++i)
            if (startsWithPath(p, protoPaths[i])) return int(i);
        return -1;
    };

    // Up-axis conversion: Z-up (Blender default) -> Y-up.  (x, y, z) -> (x, z, -y)
    glm::mat4 C(1.0f);
    if (scene.convertedFromZUp) {
        C[1] = glm::vec4(0, 0, -1, 0);
        C[2] = glm::vec4(0, 1, 0, 0);
    }
    const glm::mat3 C3(C);

    for (const auto& pl : placements) {
        if (pl.tydraMesh >= int(tydraToMesh.size()) || tydraToMesh[size_t(pl.tydraMesh)] < 0) continue;
        if (prototypeOf(pl.path) >= 0) continue;
        scene.instances.push_back({uint32_t(tydraToMesh[size_t(pl.tydraMesh)]), C * pl.world, pl.path});
    }

    for (const auto& pi : info.instancers) {
        size_t created = 0;
        for (size_t i = 0; i < pi.protoIndices.size(); ++i) {
            const int pidx = pi.protoIndices[i];
            if (pidx < 0 || size_t(pidx) >= pi.prototypes.size()) continue;
            const std::string& proto = pi.prototypes[size_t(pidx)];
            glm::mat4 pointXf(1.0f);
            if (i < pi.positions.size()) pointXf = glm::translate(pointXf, pi.positions[i]);
            if (i < pi.orientations.size()) pointXf = pointXf * glm::mat4_cast(glm::normalize(pi.orientations[i]));
            if (i < pi.scales.size()) pointXf = glm::scale(pointXf, pi.scales[i]);
            glm::mat4 protoParentInv(1.0f);
            if (auto it = info.parentWorld.find(proto); it != info.parentWorld.end()) protoParentInv = glm::inverse(it->second);
            for (const auto& pl : placements) {
                if (!startsWithPath(pl.path, proto) || tydraToMesh[size_t(pl.tydraMesh)] < 0) continue;
                const glm::mat4 world = pi.world * pointXf * protoParentInv * pl.world;
                scene.instances.push_back({uint32_t(tydraToMesh[size_t(pl.tydraMesh)]), C * world, pl.path});
                ++created;
            }
        }
        if (opt.verbose) std::printf("  [instancer] %s : %zu points -> %zu instances\n", pi.path.c_str(), pi.protoIndices.size(), created);
    }

    // ---- 6. Camera --------------------------------------------------------------------
    timer.next("camera", "Reading cameras");
    for (const CameraInfo& c : info.cameras) {
        const glm::mat4 w = C * c.world;
        SceneCamera sc;
        sc.valid      = true;
        sc.name       = c.name;
        sc.exposureEV = c.exposureEV;
        sc.position   = glm::vec3(w[3]);
        sc.forward    = glm::normalize(glm::mat3(w) * glm::vec3(0, 0, -1));
        const float yfov = 2.0f * std::atan(0.5f * c.verticalAperture / std::max(c.focalLength, 1e-3f));
        sc.vfovDeg    = (std::isfinite(yfov) && yfov > 0.01f && yfov < 3.0f) ? glm::degrees(yfov) : 50.0f;
        sc.nearPlane  = std::max(c.znear, 1e-4f);
        sc.farPlane   = std::max(c.zfar, sc.nearPlane * 10.0f);
        scene.cameras.push_back(sc);
    }
    if (!scene.cameras.empty()) {
        scene.camera = scene.cameras.front();
    } else if (!cameras.empty()) {
        const auto& [camId, camWorld] = cameras.front();
        if (camId >= 0 && size_t(camId) < rs.cameras.size()) {
            ty::RenderCamera rc = rs.cameras[size_t(camId)];
            const glm::mat4 w = C * camWorld;
            scene.camera.valid     = true;
            scene.camera.position  = glm::vec3(w[3]);
            scene.camera.forward   = glm::normalize(glm::mat3(w) * glm::vec3(0, 0, -1));
            const float yfov       = rc.yfov();
            scene.camera.vfovDeg   = (std::isfinite(yfov) && yfov > 0.01f && yfov < 3.0f) ? glm::degrees(yfov) : 50.0f;
            scene.camera.nearPlane = std::max(rc.znear, 1e-4f);
            scene.camera.farPlane  = std::max(rc.zfar, scene.camera.nearPlane * 10.0f);
        }
    }

    // ---- 7. Lights -----------------------------------------------------------------------
    timer.next("environment (EXR + CDF)", "Loading the sky (EXR) and building its sampling tables", 0.01f);
    for (DistantLight L : info.distant) {
        L.direction = glm::normalize(C3 * L.direction);
        scene.distantLights.push_back(L);
    }
    // Brightest first: the rasterizer's shadowed sun and the sky-alignment check use front().
    std::stable_sort(scene.distantLights.begin(), scene.distantLights.end(), [](const DistantLight& a, const DistantLight& b) {
        auto y = [](const glm::vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
        return y(a.irradiance()) > y(b.irradiance());
    });
    for (LocalLight L : info.local) {
        L.center = glm::vec3(C * glm::vec4(L.center, 1.0f));
        L.axisU  = glm::normalize(C3 * L.axisU);
        L.axisV  = glm::normalize(C3 * L.axisV);
        L.normal   = glm::normalize(C3 * L.normal);
        L.spotAxis = glm::normalize(C3 * L.spotAxis);
        scene.localLights.push_back(L);
    }
    warn += info.lightWarn;
    std::string envFile = opt.envOverride;
    if (info.dome.found) {
        const glm::mat3 R = C3 * glm::mat3(info.dome.world);
        scene.env.localToWorld = glm::mat3(glm::normalize(R[0]), glm::normalize(R[1]), glm::normalize(R[2]));
        scene.env.intensity    = info.dome.intensity;
        scene.env.exposure     = info.dome.exposure;
        scene.env.color        = info.dome.color;
        if (envFile.empty()) envFile = resolveAssetPath(info.dome.file, baseDir);
    } else {
        // USD dome textures are +Y-pole; in a Z-up stage the authoring convention is a pole along +Z.
        scene.env.localToWorld = glm::mat3(1.0f);
    }
    if (!envFile.empty() && !fs::exists(fromUtf8(envFile))) {
        warn += "dome light texture not found: '" + envFile + "' - using procedural sky\n";
        envFile.clear();
    }
    {
        std::string envErr;
        if (!setupEnvironment(scene, envFile, envErr)) {
            warn += "environment load failed (" + envErr + ") - using procedural sky\n";
            if (!setupEnvironment(scene, "", envErr)) {
                err = "failed to create procedural sky: " + envErr;
                return false;
            }
        }
    }

    // ---- 8. Statistics ------------------------------------------------------------------
    timer.next("statistics", "Computing statistics");
    scene.computeBounds();
    for (const auto& m : scene.meshes) scene.stats.uniqueTriangles += m.triangleCount();
    for (const auto& inst : scene.instances) {
        const Mesh& m = scene.meshes[inst.mesh];
        scene.stats.instancedTriangles += m.triangleCount();
        for (uint32_t t = 0; t < m.triangleCount(); ++t)
            if (scene.materials[m.triMaterial[t]].isEmissive()) ++scene.stats.emissiveTriangles;
    }
    timer.next("");
    scene.stats.loadSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (opt.verbose) {
        printWarningSummary(warn);
        std::printf("Scene '%s'\n", path.c_str());
        std::printf("  upAxis %s%s, metersPerUnit %.4g\n", scene.convertedFromZUp ? "Z" : "Y",
                    scene.convertedFromZUp ? " (converted to Y-up)" : "", scene.metersPerUnit);
        std::printf("  %zu USD mesh prims -> %zu unique meshes (BLAS), %zu instances (TLAS)\n",
                    scene.stats.meshPrimsInUsd, scene.meshes.size(), scene.instances.size());
        std::printf("  %zu unique / %zu instanced triangles, %zu emissive\n", scene.stats.uniqueTriangles,
                    scene.stats.instancedTriangles, scene.stats.emissiveTriangles);
        std::printf("  %zu materials, %zu textures (%.1f MB VRAM path tracer, ~%.1f MB raster previews)\n",
                    scene.materials.size(), scene.images.size(), double(scene.stats.textureBytes) / (1024.0 * 1024.0),
                    double(scene.stats.previewBytes) / (1024.0 * 1024.0));
        if (scene.stats.texturesDownsized > 0)
            std::printf("  %zu of %zu textures downsized to fit the VRAM budget (max %d px)\n",
                        scene.stats.texturesDownsized, scene.images.size(), scene.stats.textureCap);
        else
            std::printf("  all textures loaded at full resolution\n");
        if (scene.stats.thinTransmissivePieces + scene.stats.solidTransmissivePieces > 0)
            std::printf("  transmissive pieces: %zu solid (closed, refracting), %zu thin (open or flat; %zu of them "
                        "closed panes)%s\n",
                        scene.stats.solidTransmissivePieces, scene.stats.thinTransmissivePieces,
                        scene.stats.closedSheetPieces,
                        opt.transmissionMode == TransmissionMode::Auto
                            ? ""
                            : (opt.transmissionMode == TransmissionMode::Solid ? " [--transmission solid]" : " [--transmission thin]"));
        if (scene.stats.flippedPieces > 0)
            std::printf("  %zu closed transmissive pieces were wound inside-out; their winding was flipped\n",
                        scene.stats.flippedPieces);
        if (scene.stats.cutoutAlphaMaterials + scene.stats.stochasticAlphaMaterials > 0)
            std::printf("  alpha materials: %zu stochastic (no threshold), %zu hard cut-out (opacityThreshold)\n",
                        scene.stats.stochasticAlphaMaterials, scene.stats.cutoutAlphaMaterials);
        std::printf("  environment: %s (%dx%d)%s\n", scene.env.path.c_str(), scene.env.image ? scene.env.image->width : 0,
                    scene.env.image ? scene.env.image->height : 0, info.dome.found ? "" : "  [no UsdLuxDomeLight]");
        std::printf("  distant lights: %zu, cameras: %zu%s\n", scene.distantLights.size(), scene.cameras.size(),
                    scene.camera.valid ? "" : " (camera placed automatically)");
        if (!scene.localLights.empty()) {
            size_t n[4] = {0, 0, 0, 0}, spots = 0;
            float  flux = 0.0f;
            for (const LocalLight& L : scene.localLights) {
                ++n[L.type];
                flux += L.power();
                spots += L.spot ? 1 : 0;
            }
            std::printf("  local lights: %zu rect, %zu disk, %zu sphere, %zu point; %zu spot cones (total flux %.1f)\n",
                        n[LocalLight::Rect], n[LocalLight::Disk], n[LocalLight::Sphere], n[LocalLight::Point], spots, flux);
        }
        // Where the sun is in the sky texture (its disc, or else a soft painted-in glow) vs. the
        // distant light that casts the shadows.  In the stage's own frame: elevation above the
        // ground plane, azimuth in it from +X towards +Y (Z-up) or -Z (Y-up).
        {
            auto describe = [&](const char* what, glm::vec3 w) {
                glm::vec3 s = glm::normalize(w);
                if (scene.convertedFromZUp) s = glm::vec3(s.x, -s.z, s.y);  // inverse of (x,y,z) -> (x,z,-y)
                const float up = scene.convertedFromZUp ? s.z : s.y;
                const float az = scene.convertedFromZUp ? std::atan2(s.y, s.x) : std::atan2(-s.z, s.x);
                std::printf("  %-15s elevation %5.1f deg, azimuth %6.1f deg\n", what,
                            glm::degrees(std::asin(std::clamp(up, -1.0f, 1.0f))), glm::degrees(az));
            };
            const bool texSky = scene.env.valid && !scene.env.procedural;
            const bool disc   = texSky && scene.env.sunSolidAngle > 0.0f;
            const bool glow   = texSky && !disc && scene.env.skyPeakRatio >= 1.5f;
            const glm::vec3 skySun =
                scene.env.localToWorld * (disc ? scene.env.sunDirLocal : scene.env.skyPeakDirLocal);
            if (disc) describe("sky sun disc:", skySun);
            if (glow) describe("sky sun glow:", skySun);
            if (!scene.distantLights.empty()) {
                const glm::vec3 L = scene.distantLights.front().direction;
                describe("distant light:", L);
                const float c   = glm::dot(glm::normalize(skySun), glm::normalize(L));
                const float deg = glm::degrees(std::acos(std::clamp(c, -1.0f, 1.0f)));
                if ((disc || glow) && deg > 5.0f)
                    std::printf("  NOTE: the sky texture's sun is %.0f deg away from the distant light - shadows\n"
                                "        will not line up with the bright part of the sky\n", deg);
            }
        }
        std::printf("  loaded in %.2f s\n", scene.stats.loadSeconds);
        timer.print();
    }
    return true;
}

}  // namespace gpt
