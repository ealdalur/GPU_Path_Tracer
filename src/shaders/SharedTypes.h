#pragma once
// ============================================================================
//  Data layout shared between host C++ (MSVC) and OptiX device code (nvcc).
//  Only POD types built from CUDA vector types - identical layout on both.
// ============================================================================
#include <cuda_runtime.h>
#include <optix_types.h>
#include <stdint.h>

namespace gpt {

enum RayType : uint32_t {
    RAY_TYPE_RADIANCE = 0,
    RAY_TYPE_SHADOW   = 1,
    RAY_TYPE_COUNT    = 2,
};

enum MaterialFlags : uint32_t {
    MAT_THIN_TRANSMISSION  = 1u << 0,  // thin-walled transmission (panes, curtains): through the sheet
    MAT_ALPHA_CUTOUT       = 1u << 1,  // opacity < opacityThreshold => hole
    MAT_EMISSIVE           = 1u << 2,
    MAT_NEEDS_ANYHIT       = 1u << 3,  // alpha or thin transmission => any-hit required
    MAT_SOLID_TRANSMISSION = 1u << 4,  // solid dielectric (glass objects): refracts in and out
    MAT_ALPHA_STOCHASTIC   = 1u << 5,  // varying opacity, no threshold: pass straight through with prob. 1 - alpha
    MAT_CLOSED_SHEET       = 1u << 6,  // thin + closed outward-wound piece: sheet evaluated on entry only
};

enum MeshFlags : uint32_t {
    MESH_HAS_NORMALS = 1u << 0,
    MESH_HAS_UVS     = 1u << 1,
};

// A (possibly) textured material input.  value = tex(uv') * scale + bias,
// uv' = [uv0; uv1] * (u, v, 1)   (UsdTransform2d folded into a 2x3 matrix).
struct GpuTexRef {
    int32_t tex     = -1;  // index into LaunchParams::textures, -1 = constant only
    int32_t channel = -1;  // 0..3 -> single channel (r,g,b,a); -1 -> rgb(a)
    int32_t pad0    = 0;
    int32_t pad1    = 0;
    float4  scale   = {1.f, 1.f, 1.f, 1.f};
    float4  bias    = {0.f, 0.f, 0.f, 0.f};
    float4  uv0     = {1.f, 0.f, 0.f, 0.f};
    float4  uv1     = {0.f, 1.f, 0.f, 0.f};
};

struct GpuMaterial {
    float3   baseColor;          float opacity;
    float3   emissive;           float metallic;
    float    roughness;          float ior;
    float    opacityThreshold;   float transmission;   // thin-glass transmission weight
    float    clearcoat;          float clearcoatRoughness;
    uint32_t flags;              float pad0;
    GpuTexRef baseColorTex;   // rgb (+a = opacity when no explicit opacity map)
    GpuTexRef emissiveTex;
    GpuTexRef metallicTex;
    GpuTexRef roughnessTex;
    GpuTexRef opacityTex;
    GpuTexRef normalTex;
    GpuTexRef clearcoatTex;
};

struct GpuMesh {
    const float3*   positions;
    const float3*   normals;       // may be null
    const float2*   uvs;           // may be null
    const uint3*    indices;
    const uint32_t* triMaterial;   // per-triangle global material index
    const int32_t*  triLightLocal; // per-triangle index into the instance's light range, -1 if not emissive
    uint32_t        numTriangles;
    uint32_t        flags;
};

struct GpuInstance {
    float4   objectToWorld[3];  // row-major 3x4
    float4   normalToWorld[3];  // inverse-transpose of the 3x3 part (rows), w unused
    uint32_t mesh;
    int32_t  lightBase;         // first GpuTriLight of this instance, -1 = none
    uint32_t pad0, pad1;
};

// World-space emissive triangle (one per emissive triangle per instance).
struct GpuTriLight {
    float3   p0;   float    area;
    float3   e1;   float    selectPdf;  // probability of picking this triangle among triangle lights
    float3   e2;   uint32_t material;
    float3   n;    uint32_t pad0;       // unit geometric normal
    float2   uv0, uv1, uv2, pad1;
};

// Equirectangular HDR dome light + 2D piecewise-constant importance distribution.
//   func[y*W+x]   = luminance * sin(theta)
//   condCdf[y*(W+1)+x] row-wise normalised CDFs, rowIntegral[y], margCdf[H+1]
struct GpuEnvironment {
    cudaTextureObject_t tex;
    const float* func;
    const float* condCdf;
    const float* rowIntegral;
    const float* margCdf;
    float4   worldToLocal[3];   // rotation rows (dome transform^-1, includes user yaw)
    float4   localToWorld[3];
    float3   tint;              // color * intensity * 2^exposure * user scale
    float    margIntegral;
    int32_t  width;
    int32_t  height;
    int32_t  enabled;
    int32_t  visibleToCamera;
};

constexpr int kMaxDistantLights = 8;

struct GpuDistantLight {
    float3  direction;     // unit vector pointing TOWARDS the light
    float   cosThetaMax;   // cone half-angle cosine (1 = delta light)
    float3  radiance;      // radiance inside the cone (or irradiance when delta)
    int32_t enabled;
    float3  tangent;       // orthonormal basis for cone sampling
    float   selectPdf;     // probability of picking this one among the distant lights
    float3  bitangent;
    float   pad1;
};

// UsdLux RectLight / DiskLight / SphereLight.  Analytic (not in the BVH): NEE samples them
// and every radiance ray is tested against them, so they light the scene without casting
// shadows or blocking other light - as USD lights don't.  Rect and disk lights emit from
// one side (along 'normal' = the light's local -Z); spheres in all directions.  A point light
// (zero-radius sphere) is a delta light: NEE only, 'radiance' holds its radiant intensity.
// UsdLuxShapingAPI cone (spot): emission along -ray within spotCos of spotAxis (local -Z),
// smoothstep over spotSmooth as Cycles does; spotCos <= -1 means no cone.
enum GpuLocalLightType : int32_t { LOCAL_LIGHT_RECT = 0, LOCAL_LIGHT_DISK = 1, LOCAL_LIGHT_SPHERE = 2, LOCAL_LIGHT_POINT = 3 };

struct GpuLocalLight {
    float3  center;   int32_t type;
    float3  axisU;    float   halfU;      // rect: unit local X and half width; disk: radius in halfU
    float3  axisV;    float   halfV;      // rect: unit local Y and half height
    float3  normal;   float   radius;     // emission side (rect / disk); sphere radius
    float3  radiance; float   area;       // emitted radiance (point: radiant intensity); surface area
    float3  spotAxis; float   selectPdf;  // cone axis; probability of picking this one among the local lights
    float   spotCos;  float   spotSmooth; // cone half-angle cosine; (1 - spotCos) * softness
    float   pad0, pad1;
};

struct LaunchParams {
    // ---- Frame / accumulation --------------------------------------------
    uint32_t width;
    uint32_t height;
    uint32_t sampleIndex;       // samples already accumulated before this launch
    uint32_t samplesThisLaunch;
    uint32_t frameSeed;
    int32_t  maxBounces;
    float    fireflyClamp;      // <= 0 disables
    uint32_t pad0;

    float4*  accumBeauty;       // running sums (linear HDR)
    float4*  accumAlbedo;
    float4*  accumNormal;       // world-space shading normal sums
    uint32_t* rayCounts;        // per-pixel rays traced in this launch (reduced on the host side)

    // ---- Camera ------------------------------------------------------------
    float3 camPos;   float pad1;
    float3 camU;     float pad2;
    float3 camV;     float pad3;
    float3 camW;     float pad4;
    float3 camForward;              // unit view direction
    float  camNear;                 // near clipping plane: camera rays start there (as in the rasterizer)

    // ---- Scene -------------------------------------------------------------
    OptixTraversableHandle     tlas;
    const GpuMesh*             meshes;
    const GpuInstance*         instances;
    const GpuMaterial*         materials;
    const cudaTextureObject_t* textures;

    // ---- Lights ------------------------------------------------------------
    const GpuTriLight* triLights;
    const float*       triLightCdf;     // numTriLights + 1 entries
    uint32_t           numTriLights;
    float              pSelectEnv;      // light-type selection probabilities (sum to 1)
    float              pSelectDistant;
    float              pSelectTri;
    float              pSelectLocal;
    const GpuLocalLight* localLights;
    uint32_t           numLocalLights;
    uint32_t           numDistant;
    GpuEnvironment     env;
    GpuDistantLight    distant[kMaxDistantLights];
};

}  // namespace gpt
