#pragma once
// ============================================================================
//  Renderer-agnostic scene representation produced by the USD loader and
//  consumed by both the OpenGL rasterizer and the OptiX path tracer.
//  Space: Y-up, right-handed, scene units (Z-up stages are converted).
// ============================================================================
#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpt {

// A material input bound to an image (UsdUVTexture), incl. UsdTransform2d.
struct TextureSlot {
    int       image   = -1;  // index into Scene::images
    int       channel = -1;  // 0..3 = r,g,b,a ; -1 = rgb(a)
    glm::vec4 scale{1.0f};
    glm::vec4 bias{0.0f};
    glm::vec3 uvRow0{1.0f, 0.0f, 0.0f};  // uv' = [row0; row1] * (u, v, 1)
    glm::vec3 uvRow1{0.0f, 1.0f, 0.0f};
    bool valid() const { return image >= 0; }
};

struct Material {
    std::string name;
    std::string path;
    glm::vec3   baseColor{0.18f};
    glm::vec3   emissive{0.0f};
    float       metallic           = 0.0f;
    float       roughness          = 0.5f;
    float       ior                = 1.5f;
    float       opacity            = 1.0f;
    float       opacityThreshold   = 0.0f;
    float       clearcoat          = 0.0f;
    float       clearcoatRoughness = 0.01f;
    // Transmission (UsdPreviewSurface: constant opacity < 1 => transmission = 1 - opacity,
    // shaped by ior and roughness).  Thin or solid is decided per connected piece of
    // geometry: open or flat pieces are thin, closed pieces with volume are solid.
    float       transmission       = 0.0f;
    bool        thinTransmissive   = false;  // thin-walled (panes, curtains): light passes through the sheet
    bool        solidTransmissive  = false;  // solid dielectric (glass objects): refracts in and out
    bool        transmissiveCandidate = false; // has transmission; thin/solid still to be decided per piece
    // Thin piece that is a closed, consistently outward-wound surface (a pane modelled as a
    // box): the sheet is evaluated once, on the entry (front-facing) hit; the exit hit is a
    // no-op, so the tint and reflection are not applied twice.
    bool        closedSheet        = false;
    // Alpha (opacity texture with varying alpha):
    bool        alphaCutout        = false;  // opacityThreshold > 0: hard cut-out at the threshold
    bool        alphaStochastic    = false;  // no threshold: rays pass straight through with probability 1 - alpha

    TextureSlot baseColorTex, emissiveTex, metallicTex, roughnessTex, opacityTex, normalTex, clearcoatTex;

    bool isEmissive() const {
        return emissiveTex.valid() || emissive.x > 0.0f || emissive.y > 0.0f || emissive.z > 0.0f;
    }
    bool isTransmissive() const { return thinTransmissive || solidTransmissive; }
    bool usesAlpha() const { return alphaCutout || alphaStochastic; }
    // Thin transmission needs any-hit for shadow-ray transmittance; solid is opaque to shadow rays.
    bool needsAnyHit() const { return usesAlpha() || thinTransmissive; }
};

struct SubMesh {
    uint32_t firstIndex = 0;  // into Mesh::indices
    uint32_t indexCount = 0;
    uint32_t material   = 0;  // global material index
};

struct Mesh {
    std::string            name;
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;   // empty or == positions.size()
    std::vector<glm::vec2> uvs;       // empty or == positions.size()
    std::vector<uint32_t>  indices;   // triangle list, sorted by material
    std::vector<uint32_t>  triMaterial;
    std::vector<SubMesh>   subMeshes;
    glm::vec3              bmin{0.0f}, bmax{0.0f};
    uint64_t               contentHash = 0;

    uint32_t triangleCount() const { return uint32_t(indices.size() / 3); }
};

struct Instance {
    uint32_t    mesh = 0;
    glm::mat4   transform{1.0f};  // object -> world
    std::string path;
};

// Device-resident texture (cudaArray + texture object) plus a down-sampled
// RGBA8 copy for the OpenGL navigation renderer.
class GpuImage {
public:
    GpuImage() = default;
    ~GpuImage();
    GpuImage(const GpuImage&)            = delete;
    GpuImage& operator=(const GpuImage&) = delete;

    std::string         path;
    int                 width          = 0;   // resolution on the GPU (after VRAM-budget downscaling)
    int                 height         = 0;
    int                 sourceWidth    = 0;   // resolution of the file
    int                 sourceHeight   = 0;
    int                 gpuChannels    = 0;   // 1, 2 or 4
    int                 bitsPerChannel = 8;   // 8, 16 or 32 (float)
    bool                srgb           = false;
    bool                floatData      = false;  // half-float texels (HDR source, e.g. an EXR emission map)
    float               previewScale   = 1.0f;   // HDR: preview stores value / previewScale (multiply back)
    cudaArray_t         array          = nullptr;
    cudaTextureObject_t tex            = 0;
    size_t              gpuBytes       = 0;

    std::vector<uint8_t> preview;  // RGBA8, same encoding as the source (sRGB for colour)
    int                  previewWidth  = 0;
    int                  previewHeight = 0;

    // Per-channel statistics of the GPU texels (0..1, before any sRGB decode), used to
    // tell e.g. a constant-alpha glass texture from a varying-alpha cut-out mask.
    float channelMin[4]  = {0, 0, 0, 0};
    float channelMax[4]  = {1, 1, 1, 1};
    float channelMean[4] = {0, 0, 0, 0};
};

struct EnvironmentLight {
    EnvironmentLight() = default;
    ~EnvironmentLight();
    EnvironmentLight(const EnvironmentLight&)            = delete;
    EnvironmentLight& operator=(const EnvironmentLight&) = delete;
    void releaseDevice();

    bool                      valid = false;
    bool                      procedural = false;
    std::string               path;
    std::unique_ptr<GpuImage> image;

    // Importance sampling distribution (device memory).
    float* dFunc        = nullptr;
    float* dCondCdf     = nullptr;
    float* dRowIntegral = nullptr;
    float* dMargCdf     = nullptr;
    float  margIntegral = 0.0f;

    glm::mat3 localToWorld{1.0f};  // dome orientation (rotation only)
    glm::vec3 color{1.0f};
    float     intensity = 1.0f;
    float     exposure  = 0.0f;
    glm::vec3 tint() const { return color * intensity * std::exp2(exposure); }

    // Summary statistics for the rasterizer (in dome-local space; transform with localToWorld).
    glm::vec3 sunDirLocal{0.0f, 1.0f, 0.0f};  // brightest texel direction
    glm::vec3 sunRadiance{0.0f};             // average radiance of the solar disc region
    float     sunSolidAngle = 0.0f;
    glm::vec3 skyPeakDirLocal{0.0f, 1.0f, 0.0f};  // soft sun: brightest above the horizon vs its row (diagnostics)
    float     skyPeakRatio  = 0.0f;              // ... its luminance / the mean of its texture row
    glm::vec3 avgUpper{0.5f};                // mean radiance of the upper (+Y local) hemisphere, sun excluded
    glm::vec3 avgLower{0.2f};
};

struct DistantLight {
    glm::vec3 direction{0.0f, 1.0f, 0.0f};  // unit, towards the light
    glm::vec3 color{1.0f};
    float     intensity = 1.0f;
    float     exposure  = 0.0f;
    float     angleDeg  = 0.53f;
    glm::vec3 irradiance() const { return color * intensity * std::exp2(exposure); }
};

// UsdLux RectLight / DiskLight / SphereLight in world space (Y-up).  'radiance' already
// includes color, intensity, 2^exposure, colorTemperature and normalize (/ area).  A Point
// (zero-radius / treatAsPoint sphere) holds its radiant intensity (W/sr) in 'radiance'.
struct LocalLight {
    enum Type { Rect = 0, Disk = 1, Sphere = 2, Point = 3 } type = Rect;
    std::string name;
    glm::vec3 center{0.0f};
    glm::vec3 axisU{1, 0, 0}, axisV{0, 1, 0};  // unit local X / Y (rect, disk)
    glm::vec3 normal{0, 0, -1};                // emitting side: local -Z (rect, disk)
    float     halfU = 0.5f, halfV = 0.5f;      // rect half extents; disk radius in halfU
    float     radius = 0.5f;                   // sphere
    float     area = 1.0f;
    glm::vec3 radiance{1.0f};
    // UsdLuxShapingAPI cone: emission within coneAngleDeg of spotAxis (local -Z), softened
    // over the outer 'softness' fraction of the cone's cosine range (Blender's spot blend).
    bool      spot = false;
    glm::vec3 spotAxis{0, 0, -1};
    float     coneAngleDeg = 90.0f;
    float     coneSoftness = 0.0f;
    float power() const;                       // emitted flux (luminance-weighted), for light selection
};

struct SceneCamera {
    bool      valid = false;
    std::string name;               // prim name (the parent Xform's name for Blender exports)
    float     exposureEV = NAN;     // userProperties:ev_exposure if authored, else NaN
    glm::vec3 position{0.0f};
    glm::vec3 forward{0.0f, 0.0f, -1.0f};
    float     vfovDeg   = 50.0f;
    float     nearPlane = 0.05f;
    float     farPlane  = 10000.0f;
};

struct SceneStats {
    size_t uniqueTriangles    = 0;
    size_t instancedTriangles = 0;
    size_t emissiveTriangles  = 0;
    size_t textureBytes       = 0;   // path-tracer textures actually on the GPU
    size_t textureBytesFullRes = 0;  // ... what they would take at full resolution
    size_t previewBytes       = 0;   // GL navigation previews (approx., incl. mips)
    int    textureCap         = 0;   // max path-tracer texture size chosen by the VRAM budget (0 = full)
    size_t texturesDownsized  = 0;   // how many textures were reduced to textureCap
    size_t thinTransmissivePieces  = 0;  // connected pieces with transmission rendered thin (open or flat)
    size_t solidTransmissivePieces = 0;  // ... rendered solid (closed, with volume)
    size_t closedSheetPieces       = 0;  // thin pieces that are closed panes (evaluated once per crossing)
    size_t flippedPieces           = 0;  // closed transmissive pieces whose winding was inside-out (fixed)
    size_t stochasticAlphaMaterials = 0; // varying-alpha materials without a threshold
    size_t cutoutAlphaMaterials     = 0; // varying-alpha materials with opacityThreshold > 0
    int    previewCap         = 1024;
    size_t meshPrimsInUsd     = 0;
    double loadSeconds        = 0.0;
};

struct Scene {
    std::string                            sourcePath;
    std::vector<Mesh>                      meshes;
    std::vector<Instance>                  instances;
    std::vector<Material>                  materials;
    std::vector<std::unique_ptr<GpuImage>> images;
    EnvironmentLight                       env;
    std::vector<DistantLight>              distantLights;
    std::vector<LocalLight>                localLights;
    SceneCamera                            camera;   // the default camera (first in the stage)
    std::vector<SceneCamera>               cameras;  // all USD cameras, stage order
    glm::vec3                              bmin{0.0f}, bmax{0.0f};
    double                                 metersPerUnit   = 1.0;
    bool                                   convertedFromZUp = false;
    SceneStats                             stats;

    void computeBounds();
    float radius() const { return 0.5f * glm::length(bmax - bmin); }
    glm::vec3 center() const { return 0.5f * (bmin + bmax); }
};

}  // namespace gpt
