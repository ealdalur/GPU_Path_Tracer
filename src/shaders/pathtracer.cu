// ============================================================================
//  GPU Path Tracer - OptiX device programs
//
//  * __raygen__pinhole   : batched progressive path tracing (N spp per launch),
//                          NEE + BSDF sampling combined with the power heuristic
//  * __closesthit__*     : minimal hit record (t, prim, instance, barycentrics)
//  * __anyhit__radiance  : alpha cut-outs
//  * __anyhit__shadow    : alpha cut-outs + coloured thin-glass transmittance
//  * __miss__*           : environment / visibility
//
//  Shading happens in raygen (iterative, max trace depth 1) which keeps the
//  OptiX continuation stack tiny and the SBT trivial (one record per ray type).
// ============================================================================
#include <optix.h>

#include "shaders/SharedTypes.h"
#include "shaders/DeviceMath.h"
#include "shaders/Random.h"
#include "shaders/Bsdf.h"

using namespace gpt;

extern "C" {
__constant__ LaunchParams params;
}

namespace {

constexpr float    kInfinity   = 1e16f;
constexpr uint32_t kMissMarker = 0xFFFFFFFFu;
constexpr float    kMinAlpha   = 0.0025f;

// ---------------------------------------------------------------------------
//  Texture helpers
// ---------------------------------------------------------------------------
GPT_INLINE float4 sampleTexRef(const GpuTexRef& r, float2 uv) {
    float2 t = make_float2(r.uv0.x * uv.x + r.uv0.y * uv.y + r.uv0.z, r.uv1.x * uv.x + r.uv1.y * uv.y + r.uv1.z);
    // USD 'st' has its origin bottom-left; image rows are stored top-down.
    const float4 v = tex2D<float4>(params.textures[r.tex], t.x, 1.0f - t.y);
    return make_float4(v.x * r.scale.x + r.bias.x, v.y * r.scale.y + r.bias.y, v.z * r.scale.z + r.bias.z,
                       v.w * r.scale.w + r.bias.w);
}

GPT_INLINE float pickChannel(float4 v, int c) {
    return c == 1 ? v.y : (c == 2 ? v.z : (c == 3 ? v.w : v.x));
}

GPT_INLINE float evalScalar(const GpuTexRef& r, float constant, float2 uv) {
    if (r.tex < 0) return constant;
    return pickChannel(sampleTexRef(r, uv), r.channel);
}

GPT_INLINE float3 evalColor(const GpuTexRef& r, float3 constant, float2 uv) {
    if (r.tex < 0) return constant;
    const float4 v = sampleTexRef(r, uv);
    if (r.channel >= 0) return f3(pickChannel(v, r.channel));
    return make_float3(v.x, v.y, v.z);
}

GPT_INLINE float evalOpacity(const GpuMaterial& m, float2 uv) {
    if (m.opacityTex.tex >= 0) return evalScalar(m.opacityTex, m.opacity, uv);
    return m.opacity;
}

GPT_INLINE float3 evalEmission(const GpuMaterial& m, float2 uv) {
    if (!(m.flags & MAT_EMISSIVE)) return f3(0.0f);
    return evalColor(m.emissiveTex, m.emissive, uv);
}

// ---------------------------------------------------------------------------
//  Geometry fetch
// ---------------------------------------------------------------------------
GPT_INLINE float2 triangleUv(const GpuMesh& mesh, uint3 tri, float b1, float b2) {
    if (!mesh.uvs) return make_float2(0.f, 0.f);
    const float b0 = 1.0f - b1 - b2;
    return mesh.uvs[tri.x] * b0 + mesh.uvs[tri.y] * b1 + mesh.uvs[tri.z] * b2;
}

struct SurfaceHit {
    float3   P;      // world position
    float3   Ng;     // world geometric normal (unit)
    float3   Ns;     // world shading normal (unit, before normal mapping)
    float3   T;      // world tangent along +u (may be zero)
    float    tangentSign;
    float2   uv;
    uint32_t material;
};

GPT_INLINE SurfaceHit fetchSurface(uint32_t instIdx, uint32_t prim, float b1, float b2) {
    const GpuInstance& inst = params.instances[instIdx];
    const GpuMesh&     mesh = params.meshes[inst.mesh];
    const uint3        tri  = mesh.indices[prim];
    const float        b0   = 1.0f - b1 - b2;

    const float3 p0 = mesh.positions[tri.x];
    const float3 p1 = mesh.positions[tri.y];
    const float3 p2 = mesh.positions[tri.z];

    SurfaceHit h;
    h.P  = xformPoint(inst.objectToWorld, p0 * b0 + p1 * b1 + p2 * b2);
    const float3 e1 = p1 - p0, e2 = p2 - p0;
    h.Ng = normalize(xformVector(inst.normalToWorld, cross(e1, e2)));
    if (mesh.normals) {
        const float3 n = mesh.normals[tri.x] * b0 + mesh.normals[tri.y] * b1 + mesh.normals[tri.z] * b2;
        h.Ns = normalize(xformVector(inst.normalToWorld, n));
        if (!isFinite3(h.Ns)) h.Ns = h.Ng;
    } else {
        h.Ns = h.Ng;
    }
    h.T = f3(0.0f);
    h.tangentSign = 1.0f;
    if (mesh.uvs) {
        const float2 w0 = mesh.uvs[tri.x], w1 = mesh.uvs[tri.y], w2 = mesh.uvs[tri.z];
        h.uv = w0 * b0 + w1 * b1 + w2 * b2;
        const float2 d1 = w1 - w0, d2 = w2 - w0;
        const float det = d1.x * d2.y - d1.y * d2.x;
        if (fabsf(det) > 1e-12f) {
            const float inv = 1.0f / det;
            h.T = xformVector(inst.objectToWorld, (e1 * d2.y - e2 * d1.y) * inv);
            h.tangentSign = det < 0.0f ? -1.0f : 1.0f;
        }
    } else {
        h.uv = make_float2(0.f, 0.f);
    }
    h.material = mesh.triMaterial[prim];
    return h;
}

GPT_INLINE ShadingMaterial evalMaterial(const GpuMaterial& gm, float2 uv) {
    ShadingMaterial m;
    m.baseColor = fminf3(fmaxf3(evalColor(gm.baseColorTex, gm.baseColor, uv), 0.0f), 1.0f);
    m.metallic  = saturate(evalScalar(gm.metallicTex, gm.metallic, uv));
    const float r = saturate(evalScalar(gm.roughnessTex, gm.roughness, uv));
    m.alpha     = fmaxf(r * r, kMinAlpha);
    m.ior       = fmaxf(gm.ior, 1.0001f);
    m.clearcoat = saturate(evalScalar(gm.clearcoatTex, gm.clearcoat, uv));
    m.ccAlpha   = fmaxf(gm.clearcoatRoughness * gm.clearcoatRoughness, kMinAlpha);
    m.opacity   = evalOpacity(gm, uv);
    m.transmission = (gm.flags & (MAT_THIN_TRANSMISSION | MAT_SOLID_TRANSMISSION)) ? saturate(gm.transmission) : 0.0f;
    m.solid        = (gm.flags & MAT_SOLID_TRANSMISSION) != 0;
    m.eta          = m.ior;  // set per hit (entering / leaving) by the integrator
    m.emission  = evalEmission(gm, uv);
    return m;
}

// Tangent-space normal mapping.
GPT_INLINE float3 applyNormalMap(const GpuMaterial& gm, const SurfaceHit& h, float3 Ns) {
    if (gm.normalTex.tex < 0) return Ns;
    if (dot(h.T, h.T) <= 0.0f) return Ns;
    const float4 t = sampleTexRef(gm.normalTex, h.uv);
    float3 nts = make_float3(t.x, t.y, t.z);
    if (dot(nts, nts) < 1e-8f) return Ns;
    nts = normalize(nts);
    const Frame f = Frame::fromNormalTangent(Ns, h.T);
    const float3 B = f.b * h.tangentSign;
    const float3 n = normalize(f.t * nts.x + B * nts.y + Ns * nts.z);
    return isFinite3(n) ? n : Ns;
}

// Opacity (UsdPreviewSurface presence) at the current any-hit intersection.
GPT_INLINE float anyHitAlpha(const GpuMaterial& gm, const GpuMesh& mesh, uint3 tri) {
    const float2 b  = optixGetTriangleBarycentrics();
    const float2 uv = triangleUv(mesh, tri, b.x, b.y);
    return saturate(evalOpacity(gm, uv));
}

// Uniform [0,1) number for stochastic alpha, decorrelated per ray and primitive (any-hit
// programs have no RNG state; ray origins / directions differ per sample).
GPT_INLINE float anyHitRandom() {
    const float3 o = optixGetWorldRayOrigin();
    const float3 d = optixGetWorldRayDirection();
    uint32_t h = hashU32(__float_as_uint(o.x) ^ hashU32(__float_as_uint(o.y) + 0x9E3779B9u));
    h = hashU32(h ^ __float_as_uint(o.z) ^ hashU32(__float_as_uint(d.x)));
    h = hashU32(h ^ __float_as_uint(d.y) ^ hashU32(__float_as_uint(d.z) + optixGetPrimitiveIndex()));
    h = hashU32(h ^ optixGetInstanceIndex());
    return float(h >> 8) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
//  Environment (equirect dome light, USD/Storm lat-long convention:
//  +Y up, u = 0.5 at +Z, u = 0.25 at +X)
// ---------------------------------------------------------------------------
GPT_INLINE float3 envToLocal(float3 d) { return normalize(xformVector(params.env.worldToLocal, d)); }

GPT_INLINE float2 envDirToUv(float3 dl) {
    float u = (atan2f(dl.z, dl.x) + kPiOver2) * kInv2Pi;
    u -= floorf(u);
    const float v = acosf(clampf(dl.y, -1.0f, 1.0f)) * kInvPi;
    return make_float2(u, v);
}

GPT_INLINE float3 envRadiance(float3 dirW) {
    const GpuEnvironment& env = params.env;
    if (!env.enabled) return f3(0.0f);
    const float2 uv = envDirToUv(envToLocal(dirW));
    const float4 c  = tex2D<float4>(env.tex, uv.x, uv.y);
    return make_float3(c.x, c.y, c.z) * env.tint;
}

GPT_INLINE float envPdf(float3 dirW) {
    const GpuEnvironment& env = params.env;
    if (!env.enabled || env.margIntegral <= 0.0f) return 0.0f;
    const float3 dl = envToLocal(dirW);
    const float sinTheta = safeSqrt(1.0f - dl.y * dl.y);
    if (sinTheta <= 1e-6f) return 0.0f;
    const float2 uv = envDirToUv(dl);
    const int x = min(int(uv.x * env.width), env.width - 1);
    const int y = min(int(uv.y * env.height), env.height - 1);
    const float pdfUv = env.func[y * env.width + x] / env.margIntegral;
    return pdfUv / (2.0f * kPi * kPi * sinTheta);
}

// Returns i such that cdf[i] <= u < cdf[i+1], cdf has n+1 entries.
GPT_INLINE int searchCdf(const float* cdf, int n, float u) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (cdf[mid] <= u) lo = mid + 1;
        else hi = mid;
    }
    return max(0, min(lo - 1, n - 1));
}

GPT_INLINE bool sampleEnv(float2 u, float3& dirW, float& pdf) {
    const GpuEnvironment& env = params.env;
    const int W = env.width, H = env.height;
    const int row = searchCdf(env.margCdf, H, u.y);
    const float c0 = env.margCdf[row], c1 = env.margCdf[row + 1];
    const float dv = c1 > c0 ? (u.y - c0) / (c1 - c0) : 0.5f;

    const float* cond = env.condCdf + size_t(row) * (W + 1);
    const int col = searchCdf(cond, W, u.x);
    const float d0 = cond[col], d1 = cond[col + 1];
    const float du = d1 > d0 ? (u.x - d0) / (d1 - d0) : 0.5f;

    const float pdfUv = env.func[size_t(row) * W + col] / env.margIntegral;
    if (pdfUv <= 0.0f) return false;

    const float uu = (col + du) / float(W);
    const float vv = (row + dv) / float(H);
    const float theta = vv * kPi, phi = uu * kTwoPi - kPiOver2;
    const float sinTheta = sinf(theta);
    if (sinTheta <= 1e-6f) return false;
    const float3 dl = make_float3(sinTheta * cosf(phi), cosf(theta), sinTheta * sinf(phi));
    dirW = normalize(xformVector(env.localToWorld, dl));
    pdf  = pdfUv / (2.0f * kPi * kPi * sinTheta);
    return true;
}

// ---------------------------------------------------------------------------
//  Light sampling
// ---------------------------------------------------------------------------
struct LightSample {
    float3 wi;
    float3 Li;
    float  pdf;      // solid angle pdf including light selection
    float  dist;
    bool   noMis;    // delta or BSDF-invisible light: no MIS weighting
};

GPT_INLINE float triLightPdfSolidAngle(const GpuTriLight& L, float dist2, float cosL) {
    if (cosL <= 1e-6f) return 0.0f;
    return params.pSelectTri * L.selectPdf * dist2 / (cosL * L.area);
}

// A distant light with a non-zero angle is a disc in the sky that rays can hit: Le is its
// radiance along dir and pdf its NEE solid-angle pdf (for MIS).  Delta lights are never hit.
GPT_INLINE bool distantDiscHit(const GpuDistantLight& d, float3 dir, float3& Le, float& pdf) {
    if (!d.enabled || params.pSelectDistant <= 0.0f || d.cosThetaMax >= 0.999999f) return false;
    if (dot(dir, d.direction) < d.cosThetaMax) return false;
    Le  = d.radiance;
    pdf = params.pSelectDistant * d.selectPdf / (kTwoPi * (1.0f - d.cosThetaMax));
    return true;
}

// Picks an index from per-item selection probabilities (linear scan: the lists are short).
template <typename T>
GPT_INLINE int pickBySelectPdf(const T* items, int n, float u) {
    float c = 0.0f;
    for (int i = 0; i < n - 1; ++i) {
        c += items[i].selectPdf;
        if (u < c) return i;
    }
    return n - 1;
}

// ---- Local (rect / disk / sphere / point) lights --------------------------------
// UsdLuxShapingAPI cone, as Cycles' spot light: smoothstep over the outer spotSmooth of the
// cosine range.  emitDir: unit direction the light emits in (-ray towards the light).
GPT_INLINE float spotMask(const GpuLocalLight& L, float3 emitDir) {
    if (L.spotCos <= -1.0f) return 1.0f;
    const float c = dot(emitDir, L.spotAxis);
    if (L.spotSmooth <= 0.0f) return c > L.spotCos ? 1.0f : 0.0f;
    const float t = fminf(fmaxf((c - L.spotCos) / L.spotSmooth, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Solid angle of a sphere light seen from P, as 1 - cos(theta_max) (stable for tiny cones).
GPT_INLINE float sphereOneMinusCos(const GpuLocalLight& L, float3 P, float& d2) {
    const float3 toC = L.center - P;
    d2 = dot(toC, toC);
    const float sin2 = fminf((L.radius * L.radius) / fmaxf(d2, 1e-20f), 1.0f);
    return sin2 / (1.0f + safeSqrt(1.0f - sin2));
}

// Solid-angle pdf (without selection) of reaching point X on L from P along dir.
GPT_INLINE float localLightPdf(const GpuLocalLight& L, float3 P, float3 X, float3 dir) {
    if (L.type == LOCAL_LIGHT_SPHERE) {
        float d2;
        const float omc = sphereOneMinusCos(L, P, d2);
        return omc > 0.0f ? 1.0f / (kTwoPi * omc) : 0.0f;
    }
    const float  cosL = -dot(dir, L.normal);
    const float3 d    = X - P;
    return cosL > 1e-6f ? dot(d, d) / (cosL * L.area) : 0.0f;
}

GPT_INLINE bool sampleLocalLight(const GpuLocalLight& L, float3 P, float2 u, float3& wi, float& dist, float& pdf) {
    if (L.type == LOCAL_LIGHT_POINT) {  // delta: the one direction, pdf 1
        const float3 d  = L.center - P;
        const float  d2 = dot(d, d);
        if (d2 <= 1e-12f) return false;
        dist = sqrtf(d2);
        wi   = d / dist;
        pdf  = 1.0f;
        return true;
    }
    if (L.type == LOCAL_LIGHT_SPHERE) {
        // Uniform sampling of the cone of directions the sphere covers.
        float d2;
        const float r2  = L.radius * L.radius;
        const float omc = sphereOneMinusCos(L, P, d2);
        if (d2 <= r2 * 1.0001f || omc <= 0.0f) return false;  // at or inside the light
        const float3 w    = (L.center - P) * rsqrtf(d2);
        const float  cosT = 1.0f - u.x * omc;
        const float  sinT = safeSqrt(1.0f - cosT * cosT);
        const float  phi  = kTwoPi * u.y;
        const Frame  f    = Frame::fromNormal(w);
        wi = normalize(f.toWorld(make_float3(sinT * cosf(phi), sinT * sinf(phi), cosT)));
        const float b = dot(wi, L.center - P);
        dist = b - safeSqrt(b * b - (d2 - r2));
        pdf  = 1.0f / (kTwoPi * omc);
        return dist > 0.0f;
    }
    float3 X;
    if (L.type == LOCAL_LIGHT_RECT) {
        X = L.center + L.axisU * ((2.0f * u.x - 1.0f) * L.halfU) + L.axisV * ((2.0f * u.y - 1.0f) * L.halfV);
    } else {
        const float r = L.halfU * sqrtf(u.x), phi = kTwoPi * u.y;
        X = L.center + L.axisU * (r * cosf(phi)) + L.axisV * (r * sinf(phi));
    }
    const float3 d  = X - P;
    const float  d2 = dot(d, d);
    if (d2 <= 1e-12f) return false;
    dist = sqrtf(d2);
    wi   = d / dist;
    pdf  = localLightPdf(L, P, X, wi);
    return pdf > 0.0f;
}

// Ray (o, d) against a local light in (tMin, tMax): the front (emitting) side of a rect or
// disk, the outside of a sphere.
GPT_INLINE bool localLightHit(const GpuLocalLight& L, float3 o, float3 d, float tMin, float tMax, float& t) {
    if (L.type == LOCAL_LIGHT_POINT) return false;  // a point is never hit
    if (L.type == LOCAL_LIGHT_SPHERE) {
        const float3 oc   = o - L.center;
        const float  b    = dot(oc, d);
        const float  c    = dot(oc, oc) - L.radius * L.radius;
        const float  disc = b * b - c;
        if (c <= 0.0f || disc < 0.0f) return false;
        t = -b - sqrtf(disc);
        return t > tMin && t < tMax;
    }
    const float denom = dot(d, L.normal);
    if (denom >= -1e-8f) return false;  // back side or edge-on: rect / disk lights are one-sided
    t = dot(L.center - o, L.normal) / denom;
    if (!(t > tMin && t < tMax)) return false;
    const float3 q = o + d * t - L.center;
    if (L.type == LOCAL_LIGHT_RECT) return fabsf(dot(q, L.axisU)) <= L.halfU && fabsf(dot(q, L.axisV)) <= L.halfV;
    return dot(q, q) <= L.halfU * L.halfU;
}

GPT_INLINE bool sampleLight(float3 P, Pcg32& rng, LightSample& ls) {
    const float uSel = rng.next1D();
    const float2 u   = rng.next2D();

    if (uSel < params.pSelectEnv) {
        float pdf;
        if (!sampleEnv(u, ls.wi, pdf)) return false;
        ls.Li    = envRadiance(ls.wi);
        ls.pdf   = pdf * params.pSelectEnv;
        ls.dist  = kInfinity;
        ls.noMis = false;
        return ls.pdf > 0.0f;
    }

    if (uSel < params.pSelectEnv + params.pSelectDistant) {
        const float uPick = (uSel - params.pSelectEnv) / params.pSelectDistant;
        const GpuDistantLight& d = params.distant[pickBySelectPdf(params.distant, int(params.numDistant), uPick)];
        const float pSel = params.pSelectDistant * d.selectPdf;
        ls.dist  = kInfinity;
        ls.noMis = d.cosThetaMax >= 0.999999f;  // a delta light is never hit by BSDF rays
        if (ls.noMis) {
            ls.wi  = d.direction;
            ls.Li  = d.radiance;  // irradiance for a delta light
            ls.pdf = pSel;
        } else {
            const float cosT = 1.0f - u.x * (1.0f - d.cosThetaMax);
            const float sinT = safeSqrt(1.0f - cosT * cosT);
            const float phi  = kTwoPi * u.y;
            ls.wi  = normalize(d.tangent * (sinT * cosf(phi)) + d.bitangent * (sinT * sinf(phi)) + d.direction * cosT);
            ls.Li  = d.radiance;
            ls.pdf = pSel / (kTwoPi * (1.0f - d.cosThetaMax));
        }
        return d.enabled && ls.pdf > 0.0f;
    }

    if (uSel < params.pSelectEnv + params.pSelectDistant + params.pSelectLocal) {
        const float uPick = (uSel - params.pSelectEnv - params.pSelectDistant) / params.pSelectLocal;
        const GpuLocalLight& L = params.localLights[pickBySelectPdf(params.localLights, int(params.numLocalLights), uPick)];
        float pdf;
        if (!sampleLocalLight(L, P, u, ls.wi, ls.dist, pdf)) return false;
        const float mask = spotMask(L, -ls.wi);
        if (mask <= 0.0f) return false;  // outside the spot cone
        ls.pdf   = params.pSelectLocal * L.selectPdf * pdf;
        ls.noMis = L.type == LOCAL_LIGHT_POINT;  // a delta light is never hit by BSDF rays
        // A point light's 'radiance' is its intensity: irradiance I / d^2 (like a delta distant light).
        ls.Li    = L.radiance * (ls.noMis ? mask / (ls.dist * ls.dist) : mask);
        return ls.pdf > 0.0f;
    }

    if (params.numTriLights == 0) return false;
    const float uTri = rng.next1D();
    const int   li   = searchCdf(params.triLightCdf, int(params.numTriLights), uTri);
    const GpuTriLight& L = params.triLights[li];
    const float su = sqrtf(u.x);
    const float b1 = 1.0f - su, b2 = u.y * su;  // barycentrics for e1, e2
    const float3 X = L.p0 + L.e1 * b1 + L.e2 * b2;
    float3 d = X - P;
    const float dist2 = dot(d, d);
    if (dist2 <= 1e-12f) return false;
    const float dist = sqrtf(dist2);
    d = d / dist;
    const float cosL = fabsf(dot(L.n, d));
    const float pdf  = triLightPdfSolidAngle(L, dist2, cosL);
    if (pdf <= 0.0f) return false;
    const float2 uv = L.uv0 * (1.0f - b1 - b2) + L.uv1 * b1 + L.uv2 * b2;
    ls.wi    = d;
    ls.Li    = evalEmission(params.materials[L.material], uv);
    ls.pdf   = pdf;
    ls.dist  = dist;
    ls.noMis = false;
    return !isBlack(ls.Li);
}

// ---------------------------------------------------------------------------
//  Tracing wrappers
// ---------------------------------------------------------------------------
struct RadianceHit {
    bool     hit;
    float    t;
    uint32_t prim;
    uint32_t inst;
    float    b1, b2;
};

GPT_INLINE RadianceHit traceRadiance(float3 o, float3 d, float tMin) {
    uint32_t p0 = 0, p1 = 0, p2 = kMissMarker, p3 = 0, p4 = 0;
    optixTrace(params.tlas, o, d, tMin, kInfinity, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE,
               RAY_TYPE_RADIANCE, RAY_TYPE_COUNT, RAY_TYPE_RADIANCE, p0, p1, p2, p3, p4);
    RadianceHit h;
    h.hit  = p2 != kMissMarker;
    h.t    = __uint_as_float(p0);
    h.prim = p1;
    h.inst = p2;
    h.b1   = __uint_as_float(p3);
    h.b2   = __uint_as_float(p4);
    return h;
}

// Returns the transmittance towards the light (0 if blocked).  viaScatteringSheet is set
// when the ray went straight through a frosted sheet (see shadowPassesSheet()).
GPT_INLINE float3 traceShadow(float3 o, float3 d, float tmax, bool& viaScatteringSheet) {
    uint32_t p0 = __float_as_uint(1.0f), p1 = __float_as_uint(1.0f), p2 = __float_as_uint(1.0f), p3 = 0u, p4 = 0u;
    optixTrace(params.tlas, o, d, 0.0f, tmax, 0.0f, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, RAY_TYPE_SHADOW,
               RAY_TYPE_COUNT, RAY_TYPE_SHADOW, p0, p1, p2, p3, p4);
    viaScatteringSheet = p4 != 0u;
    if (p3 == 0u) return f3(0.0f);
    return make_float3(__uint_as_float(p0), __uint_as_float(p1), __uint_as_float(p2));
}

GPT_INLINE void addContribution(float3& L, float3 c, bool indirect) {
    if (!isFinite3(c)) return;
    if (indirect && params.fireflyClamp > 0.0f) {
        const float m = maxComp(c);
        if (m > params.fireflyClamp) c = c * (params.fireflyClamp / m);
    }
    L += c;
}

// ---------------------------------------------------------------------------
//  The path integrator
// ---------------------------------------------------------------------------
// Metals smoother than this GGX alpha (roughness 0.1) count as mirrors for the denoiser guides.
constexpr float kGuideMirrorAlpha = 0.01f;
struct PathResult {
    float3   radiance;
    float3   albedo;
    float3   normal;
    uint32_t rays;
};

GPT_INLINE PathResult tracePath(float3 origin, float3 dir, Pcg32& rng) {
    PathResult res;
    res.radiance = f3(0.0f);
    res.albedo   = f3(0.0f);
    res.normal   = f3(0.0f);
    res.rays     = 0;

    float3 beta      = f3(1.0f);
    bool   prevDelta = true;        // camera rays behave like a delta event for MIS
    float  prevPdf   = 0.0f;
    float3 prevPos   = origin;
    int    scatters  = 0;           // non-delta scattering events (counted against maxBounces)
    int    glassEvents = 0;         // delta glass reflections / refractions / pass-throughs
    bool   guideDone = false;
    float3 guideTint = f3(1.0f);    // colour of the mirrors / clear glass the guides looked through
    // Frosted sheets pass shadow rays for wide receiver lobes (see kShadowSheetAlpha).  On
    // the current path segment:
    //  * sheetsCovered: the segment was sampled from a wide lobe of a vertex whose NEE already
    //    went through any frosted sheet on it, so such a sheet skips its own far-side NEE;
    //  * lightsCovered: the segment scattered through such a sheet, so a light it hits was
    //    already counted by that NEE and is skipped.
    bool   sheetsCovered = false;
    bool   lightsCovered = false;
    // Still on the camera ray (or straight on through clear sheets): local lights are not
    // seen directly by the camera, only in reflections / refractions and by their light.
    bool   cameraSegment = true;
    // The camera ray starts at the near plane, as the rasterizer clips (a camera behind a
    // wall with its clip start past the wall looks into the room).  The direction is
    // unchanged, so the field of view is too.
    float  tMin = params.camNear > 0.0f ? params.camNear / fmaxf(dot(dir, params.camForward), 1e-3f) : 0.0f;
    // Glass interactions get their own budget: a wine glass alone needs 6-8 interfaces.
    constexpr int kMaxGlassEvents = 24;
    const int maxIterations = params.maxBounces + kMaxGlassEvents + 2;

    for (int iter = 0; iter < maxIterations; ++iter) {
        const RadianceHit rh = traceRadiance(origin, dir, tMin);
        ++res.rays;

        // Local lights in front of the surface (or the sky) along this segment.
        if (params.numLocalLights > 0 && !lightsCovered && !cameraSegment) {
            const float tEnd = rh.hit ? rh.t : kInfinity;
            for (uint32_t li = 0; li < params.numLocalLights; ++li) {
                const GpuLocalLight& L = params.localLights[li];
                float t;
                if (!localLightHit(L, origin, dir, tMin, tEnd, t)) continue;
                float w = 1.0f;
                if (!prevDelta)
                    w = powerHeuristic(prevPdf, params.pSelectLocal * L.selectPdf *
                                                    localLightPdf(L, prevPos, origin + dir * t, dir));
                addContribution(res.radiance, beta * L.radiance * (spotMask(L, -dir) * w), scatters >= 2);
            }
        }
        tMin = 0.0f;

        if (!rh.hit) {
            if (params.env.enabled && !lightsCovered && (scatters > 0 || params.env.visibleToCamera)) {
                const float3 Le = envRadiance(dir);
                float w = 1.0f;
                if (!prevDelta) w = powerHeuristic(prevPdf, envPdf(dir) * params.pSelectEnv);
                addContribution(res.radiance, beta * Le * w, scatters >= 2);
                if (!guideDone) res.albedo = guideTint * fminf3(Le, 1.0f);
            }
            // The sun disc (MIS against its NEE samples).  Seen by the camera when the dome is.
            if (!lightsCovered && (scatters > 0 || params.env.visibleToCamera || !params.env.enabled)) {
                for (uint32_t di = 0; di < params.numDistant; ++di) {
                    float3 Ls;
                    float  sunPdf;
                    if (!distantDiscHit(params.distant[di], dir, Ls, sunPdf)) continue;
                    const float w = prevDelta ? 1.0f : powerHeuristic(prevPdf, sunPdf);
                    addContribution(res.radiance, beta * Ls * w, scatters >= 2);
                }
            }
            break;
        }

        const SurfaceHit  sh = fetchSurface(rh.inst, rh.prim, rh.b1, rh.b2);
        const GpuMaterial& gm = params.materials[sh.material];
        const float3 wo = -dir;

        // Two-sided shading: orient normals towards the viewer.  For solid glass the side
        // that was hit tells whether the ray enters (front face) or leaves the object.
        float3 Ng = sh.Ng;
        float3 Ns = sh.Ns;
        const bool frontFace = dot(Ng, wo) >= 0.0f;
        if (!frontFace) { Ng = -Ng; Ns = -Ns; }

        // Closed thin pane (a box of glass): the whole sheet - reflection, tint,
        // transmission - was evaluated on the entry face, so leaving it changes nothing.
        if ((gm.flags & MAT_CLOSED_SHEET) && !frontFace) {
            if (++glassEvents > kMaxGlassEvents) break;
            origin = offsetRay(sh.P, -Ng);
            continue;
        }
        Ns = applyNormalMap(gm, sh, Ns);
        if (dot(Ns, wo) <= 1e-4f) Ns = Ng;

        ShadingMaterial m = evalMaterial(gm, sh.uv);
        if (m.solid) m.eta = frontFace ? m.ior : 1.0f / m.ior;

        // Emission (with MIS against triangle-light NEE).
        if (!isBlack(m.emission) && !lightsCovered) {
            float w = 1.0f;
            if (!prevDelta) {
                const GpuInstance& inst = params.instances[rh.inst];
                const GpuMesh&     mesh = params.meshes[inst.mesh];
                float lightPdf = 0.0f;
                if (inst.lightBase >= 0 && mesh.triLightLocal) {
                    const int local = mesh.triLightLocal[rh.prim];
                    if (local >= 0) {
                        const GpuTriLight& L = params.triLights[inst.lightBase + local];
                        const float3 d = sh.P - prevPos;
                        lightPdf = triLightPdfSolidAngle(L, dot(d, d), fabsf(dot(L.n, dir)));
                    }
                }
                w = powerHeuristic(prevPdf, lightPdf);
            }
            addContribution(res.radiance, beta * m.emission * w, scatters >= 2);
        }

        // Denoiser guide layers (albedo, normal) come from the first surface seen "as itself".
        // Clear glass and mirror-like metals are looked through: the guides take the surface
        // seen in / through them, tinted by their colour.  Otherwise a mirror would hand the
        // denoiser a flat, uniform plane and it would smear everything reflected in it.
        if (!guideDone) {
            const bool clearGlass = m.transmission >= 0.5f && !roughTransmission(m);
            const bool mirror     = m.metallic >= 0.5f && m.alpha < kGuideMirrorAlpha;
            if (clearGlass || mirror) {
                guideTint *= m.baseColor;
            } else {
                res.albedo = guideTint * m.baseColor;
                res.normal = Ns;
                guideDone  = true;
            }
        }

        if (scatters >= params.maxBounces) break;

        const Frame  frame = Frame::fromNormalTangent(Ns, sh.T);
        const float3 woL   = frame.toLocal(wo);

        // ---- Next-event estimation ---------------------------------------
        // A frosted sheet whose far side an earlier NEE vertex already reached does not
        // sample lights behind it (that light would be counted twice).
        const bool skipBackNee = sheetsCovered && scatteringShadowSheet(m);
        if (hasContinuousLobes(m)) {
            LightSample ls;
            if (sampleLight(sh.P, rng, ls)) {
                const float3 wiL = frame.toLocal(ls.wi);
                // Lights in front of the surface, or behind it for rough thin transmission
                // (light scattering through a curtain / frosted pane).
                const bool front = wiL.z > 0.0f && dot(ls.wi, Ng) > 0.0f;
                const bool back  = wiL.z < 0.0f && dot(ls.wi, Ng) < 0.0f && transmitsThroughSheet(m) && !skipBackNee;
                if (front || back) {
                    float bsdfPdf, bsdfPdfWide;
                    const float3 f = evalBsdf(m, woL, wiL, bsdfPdf, &bsdfPdfWide);
                    if (!isBlack(f)) {
                        const float tmax = ls.dist >= kInfinity ? kInfinity : ls.dist * (1.0f - 1e-3f);
                        bool viaSheet = false;
                        const float3 Tr = traceShadow(offsetRay(sh.P, front ? Ng : -Ng), ls.wi, tmax, viaSheet);
                        ++res.rays;
                        if (!isBlack(Tr)) {
                            // Through a frosted sheet only the wide lobes' share is taken here;
                            // their BSDF-sampled counterpart is skipped (lightsCovered).
                            const float w = viaSheet    ? (bsdfPdf > 0.0f ? bsdfPdfWide / bsdfPdf : 0.0f)
                                            : ls.noMis ? 1.0f
                                                       : powerHeuristic(ls.pdf, bsdfPdf);
                            addContribution(res.radiance, beta * f * Tr * ls.Li * (fabsf(wiL.z) * w / ls.pdf), scatters >= 1);
                        }
                    }
                }
            }
        }

        // ---- BSDF sampling ------------------------------------------------
        BsdfSample bs;
        const float uLobe = rng.next1D();
        if (!sampleBsdf(m, woL, uLobe, rng.next2D(), bs)) break;
        const float3 wiW = normalize(frame.toWorld(bs.wi));

        // Delta and refraction events use the separate glass budget, not maxBounces.
        if ((bs.isDelta || bs.refracted) && ++glassEvents > kMaxGlassEvents) break;

        if (bs.passThrough) {
            // Null-scattering through a smooth thin sheet: keep direction + MIS state so that
            // sunlight reaching the interior through windows is not double counted.
            beta *= bs.weight;
            origin = offsetRay(sh.P, -Ng);
            // Null event: coverage of the segment carries on unchanged.
        } else if (bs.refracted) {
            cameraSegment = false;
            // Solid transmission (smooth or rough): continue on the other side.  Lights
            // seen through refraction are never sampled by NEE, so no MIS weight applies.
            if (dot(wiW, Ng) >= 0.0f) break;  // shading-normal inconsistency guard
            beta *= bs.weight;
            origin    = offsetRay(sh.P, -Ng);
            dir       = wiW;
            sheetsCovered = lightsCovered = false;
            prevDelta = true;
            prevPdf   = 0.0f;
            prevPos   = sh.P;
        } else if (bs.transmitted) {
            cameraSegment = false;
            // Rough thin transmission: a real (non-delta) scattering event on the far side.
            if (dot(wiW, Ng) >= 0.0f) break;
            beta *= bs.weight;
            origin    = offsetRay(sh.P, -Ng);
            dir       = wiW;
            // If this sheet skipped its far-side NEE, the lights behind it (and behind further
            // frosted sheets) belong to the earlier NEE; otherwise this vertex starts afresh.
            if (skipBackNee) {
                lightsCovered = true;
                sheetsCovered = true;
            } else {
                lightsCovered = false;
                sheetsCovered = bs.wide;
            }
            prevDelta = false;
            prevPdf   = bs.pdf;
            prevPos   = sh.P;
            ++scatters;
            if (scatters >= 3) {
                const float q = fminf(maxComp(beta), 0.95f);
                if (rng.next1D() >= q) break;
                beta = beta / q;
            }
        } else {
            if (dot(wiW, Ng) <= 0.0f) break;  // shading-normal light leak guard
            cameraSegment = false;
            beta *= bs.weight;
            origin    = offsetRay(sh.P, Ng);
            dir       = wiW;
            // A wide-lobe bounce did NEE through frosted sheets; glossy and delta ones did not.
            sheetsCovered = !bs.isDelta && bs.wide;
            lightsCovered = false;
            prevDelta = bs.isDelta;
            prevPdf   = bs.pdf;
            prevPos   = sh.P;
            if (!bs.isDelta) ++scatters;  // mirror reflections off glass use the glass budget

            // Russian roulette after a few real bounces.
            if (scatters >= 3) {
                const float q = fminf(maxComp(beta), 0.95f);
                if (rng.next1D() >= q) break;
                beta = beta / q;
            }
        }
        if (isBlack(beta) || !isFinite3(beta)) break;
    }
    return res;
}

}  // namespace

// ============================================================================
//  Programs
// ============================================================================
extern "C" __global__ void __raygen__pinhole() {
    const uint3 idx = optixGetLaunchIndex();
    const uint32_t px = idx.x, py = idx.y;
    if (px >= params.width || py >= params.height) return;
    const uint32_t pixel = py * params.width + px;

    float3   sumL = f3(0.0f), sumA = f3(0.0f), sumN = f3(0.0f);
    uint32_t rays = 0;
    const float invW = 1.0f / float(params.width), invH = 1.0f / float(params.height);

    for (uint32_t s = 0; s < params.samplesThisLaunch; ++s) {
        Pcg32 rng = makeRng(pixel, params.sampleIndex + s, params.frameSeed);
        const float2 j  = rng.next2D();
        const float  sx = (float(px) + j.x) * invW * 2.0f - 1.0f;
        const float  sy = (float(py) + j.y) * invH * 2.0f - 1.0f;  // row 0 = bottom (GL convention)
        const float3 dir = normalize(params.camW + params.camU * sx + params.camV * sy);

        const PathResult r = tracePath(params.camPos, dir, rng);
        if (isFinite3(r.radiance)) sumL += r.radiance;
        sumA += r.albedo;
        sumN += r.normal;
        rays += r.rays;
    }

    const float n = float(params.samplesThisLaunch);
    if (params.sampleIndex == 0) {
        params.accumBeauty[pixel] = make_float4(sumL.x, sumL.y, sumL.z, n);
        params.accumAlbedo[pixel] = make_float4(sumA.x, sumA.y, sumA.z, n);
        params.accumNormal[pixel] = make_float4(sumN.x, sumN.y, sumN.z, n);
    } else {
        float4 b = params.accumBeauty[pixel];
        float4 a = params.accumAlbedo[pixel];
        float4 nn = params.accumNormal[pixel];
        params.accumBeauty[pixel] = make_float4(b.x + sumL.x, b.y + sumL.y, b.z + sumL.z, b.w + n);
        params.accumAlbedo[pixel] = make_float4(a.x + sumA.x, a.y + sumA.y, a.z + sumA.z, a.w + n);
        params.accumNormal[pixel] = make_float4(nn.x + sumN.x, nn.y + sumN.y, nn.z + sumN.z, nn.w + n);
    }
    params.rayCounts[pixel] = rays;
}

extern "C" __global__ void __closesthit__radiance() {
    const float2 b = optixGetTriangleBarycentrics();
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
    optixSetPayload_2(optixGetInstanceIndex());
    optixSetPayload_3(__float_as_uint(b.x));
    optixSetPayload_4(__float_as_uint(b.y));
}

extern "C" __global__ void __miss__radiance() { optixSetPayload_2(kMissMarker); }

extern "C" __global__ void __anyhit__radiance() {
    const GpuInstance& inst = params.instances[optixGetInstanceIndex()];
    const GpuMesh&     mesh = params.meshes[inst.mesh];
    const uint32_t     prim = optixGetPrimitiveIndex();
    const GpuMaterial& gm   = params.materials[mesh.triMaterial[prim]];
    if (gm.flags & MAT_ALPHA_CUTOUT) {
        if (anyHitAlpha(gm, mesh, mesh.indices[prim]) < gm.opacityThreshold) optixIgnoreIntersection();
    } else if (gm.flags & MAT_ALPHA_STOCHASTIC) {
        // Presence: the ray continues straight through with probability 1 - alpha.
        if (anyHitRandom() >= anyHitAlpha(gm, mesh, mesh.indices[prim])) optixIgnoreIntersection();
    }
}

// Multiplies the shadow-ray transmittance carried in payload 0..2 by T; terminates the
// ray as blocked once (almost) nothing gets through.
GPT_INLINE void attenuateShadow(float3 T) {
    const float3 att = make_float3(__uint_as_float(optixGetPayload_0()) * T.x,
                                   __uint_as_float(optixGetPayload_1()) * T.y,
                                   __uint_as_float(optixGetPayload_2()) * T.z);
    if (maxComp(att) < 1e-4f) {
        optixTerminateRay();  // effectively opaque
        return;
    }
    optixSetPayload_0(__float_as_uint(att.x));
    optixSetPayload_1(__float_as_uint(att.y));
    optixSetPayload_2(__float_as_uint(att.z));
    optixIgnoreIntersection();
}

extern "C" __global__ void __anyhit__shadow() {
    const GpuInstance& inst = params.instances[optixGetInstanceIndex()];
    const GpuMesh&     mesh = params.meshes[inst.mesh];
    const uint32_t     prim = optixGetPrimitiveIndex();
    const uint3        tri  = mesh.indices[prim];
    const GpuMaterial& gm   = params.materials[mesh.triMaterial[prim]];

    if (gm.flags & MAT_ALPHA_CUTOUT) {
        if (anyHitAlpha(gm, mesh, tri) < gm.opacityThreshold) {
            optixIgnoreIntersection();
            return;
        }
    } else if (gm.flags & MAT_ALPHA_STOCHASTIC) {
        // Expected visibility of stochastic alpha: noise-free leaf / card shadows.
        const float a = anyHitAlpha(gm, mesh, tri);
        if (a < 1.0f) {
            attenuateShadow(f3(1.0f - a));
            return;
        }
    }
    if (gm.flags & MAT_THIN_TRANSMISSION) {
        const float3 p0 = mesh.positions[tri.x], p1 = mesh.positions[tri.y], p2 = mesh.positions[tri.z];
        const float3 Ng  = normalize(xformVector(inst.normalToWorld, cross(p1 - p0, p2 - p0)));
        const float3 dir = optixGetWorldRayDirection();
        // Closed pane: attenuated once, on the entry face; the exit face is a no-op.
        if ((gm.flags & MAT_CLOSED_SHEET) && dot(Ng, dir) > 0.0f) {
            optixIgnoreIntersection();
            return;
        }
        const float2 b  = optixGetTriangleBarycentrics();
        const float2 uv = triangleUv(mesh, tri, b.x, b.y);
        const ShadingMaterial m = evalMaterial(gm, uv);
        // Clear and frosted sheets pass shadow rays straight through.  Diffusing sheets
        // (curtains) block them - their light reaches the far side through the BSDF.
        if (shadowPassesSheet(m)) {
            if (roughTransmission(m)) optixSetPayload_4(1u);
            attenuateShadow(thinTransmittance(m, dot(Ng, dir)));
            return;
        }
    }
    optixTerminateRay();  // opaque blocker
}

extern "C" __global__ void __miss__shadow() { optixSetPayload_3(1u); }
