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
    m.transmission = (gm.flags & (MAT_THIN_GLASS | MAT_SOLID_GLASS)) ? saturate(gm.transmission) : 0.0f;
    m.solidGlass   = (gm.flags & MAT_SOLID_GLASS) != 0;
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

// Alpha-cutout test shared by both any-hit programs.  Returns true if the hit is a hole.
GPT_INLINE bool isCutoutHole(const GpuMaterial& gm, const GpuMesh& mesh, uint3 tri) {
    if (!(gm.flags & MAT_ALPHA_CUTOUT)) return false;
    const float2 b  = optixGetTriangleBarycentrics();
    const float2 uv = triangleUv(mesh, tri, b.x, b.y);
    float alpha = evalOpacity(gm, uv);
    if (gm.opacityTex.tex < 0 && gm.baseColorTex.tex >= 0 && gm.baseColorTex.channel < 0) {
        // Opacity carried in the base-colour alpha channel.
        alpha *= sampleTexRef(gm.baseColorTex, uv).w;
    }
    return alpha < gm.opacityThreshold;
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
        const GpuDistantLight& d = params.distant;
        ls.dist  = kInfinity;
        ls.noMis = true;  // never hit by BSDF rays
        if (d.cosThetaMax >= 0.999999f) {
            ls.wi  = d.direction;
            ls.Li  = d.radiance;  // irradiance for a delta light
            ls.pdf = params.pSelectDistant;
        } else {
            const float cosT = 1.0f - u.x * (1.0f - d.cosThetaMax);
            const float sinT = safeSqrt(1.0f - cosT * cosT);
            const float phi  = kTwoPi * u.y;
            ls.wi  = normalize(d.tangent * (sinT * cosf(phi)) + d.bitangent * (sinT * sinf(phi)) + d.direction * cosT);
            ls.Li  = d.radiance;
            ls.pdf = params.pSelectDistant / (kTwoPi * (1.0f - d.cosThetaMax));
        }
        return true;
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

GPT_INLINE RadianceHit traceRadiance(float3 o, float3 d) {
    uint32_t p0 = 0, p1 = 0, p2 = kMissMarker, p3 = 0, p4 = 0;
    optixTrace(params.tlas, o, d, 0.0f, kInfinity, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE,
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

// Returns the transmittance towards the light (0 if blocked).
GPT_INLINE float3 traceShadow(float3 o, float3 d, float tmax) {
    uint32_t p0 = __float_as_uint(1.0f), p1 = __float_as_uint(1.0f), p2 = __float_as_uint(1.0f), p3 = 0u, p4 = 0u;
    optixTrace(params.tlas, o, d, 0.0f, tmax, 0.0f, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, RAY_TYPE_SHADOW,
               RAY_TYPE_COUNT, RAY_TYPE_SHADOW, p0, p1, p2, p3, p4);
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
    // Glass interactions get their own budget: a wine glass alone needs 6-8 interfaces.
    constexpr int kMaxGlassEvents = 24;
    const int maxIterations = params.maxBounces + kMaxGlassEvents + 2;

    for (int iter = 0; iter < maxIterations; ++iter) {
        const RadianceHit rh = traceRadiance(origin, dir);
        ++res.rays;

        if (!rh.hit) {
            if (params.env.enabled && (scatters > 0 || params.env.visibleToCamera)) {
                const float3 Le = envRadiance(dir);
                float w = 1.0f;
                if (!prevDelta) w = powerHeuristic(prevPdf, envPdf(dir) * params.pSelectEnv);
                addContribution(res.radiance, beta * Le * w, scatters >= 2);
                if (!guideDone) res.albedo = fminf3(Le, 1.0f);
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
        Ns = applyNormalMap(gm, sh, Ns);
        if (dot(Ns, wo) <= 1e-4f) Ns = Ng;

        ShadingMaterial m = evalMaterial(gm, sh.uv);
        if (m.solidGlass) m.eta = frontFace ? m.ior : 1.0f / m.ior;

        // Emission (with MIS against triangle-light NEE).
        if (!isBlack(m.emission)) {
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

        // Denoiser guide layers: first non-glass surface.
        if (!guideDone && m.transmission < 0.5f) {
            res.albedo = m.baseColor;
            res.normal = Ns;
            guideDone  = true;
        }

        if (scatters >= params.maxBounces) break;

        const Frame  frame = Frame::fromNormalTangent(Ns, sh.T);
        const float3 woL   = frame.toLocal(wo);

        // ---- Next-event estimation ---------------------------------------
        if (hasContinuousLobes(m)) {
            LightSample ls;
            if (sampleLight(sh.P, rng, ls)) {
                const float3 wiL = frame.toLocal(ls.wi);
                if (wiL.z > 0.0f && dot(ls.wi, Ng) > 0.0f) {
                    float bsdfPdf;
                    const float3 f = evalBsdf(m, woL, wiL, bsdfPdf);
                    if (!isBlack(f)) {
                        const float tmax = ls.dist >= kInfinity ? kInfinity : ls.dist * (1.0f - 1e-3f);
                        const float3 Tr = traceShadow(offsetRay(sh.P, Ng), ls.wi, tmax);
                        ++res.rays;
                        if (!isBlack(Tr)) {
                            const float w = ls.noMis ? 1.0f : powerHeuristic(ls.pdf, bsdfPdf);
                            addContribution(res.radiance, beta * f * Tr * ls.Li * (wiL.z * w / ls.pdf), scatters >= 1);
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

        if (bs.isDelta && ++glassEvents > kMaxGlassEvents) break;

        if (bs.passThrough) {
            // Null-scattering through thin glass: keep direction + MIS state so that
            // sunlight reaching the interior through windows is not double counted.
            beta *= bs.weight;
            origin = offsetRay(sh.P, -Ng);
        } else if (bs.refracted) {
            // Solid glass: continue on the other side of the interface.
            if (dot(wiW, Ng) >= 0.0f) break;  // shading-normal inconsistency guard
            beta *= bs.weight;
            origin    = offsetRay(sh.P, -Ng);
            dir       = wiW;
            prevDelta = true;
            prevPdf   = 0.0f;
            prevPos   = sh.P;
        } else {
            if (dot(wiW, Ng) <= 0.0f) break;  // shading-normal light leak guard
            beta *= bs.weight;
            origin    = offsetRay(sh.P, Ng);
            dir       = wiW;
            prevDelta = bs.isDelta;
            prevPdf   = bs.pdf;
            prevPos   = sh.P;
            if (!bs.isDelta) ++scatters;  // glass mirror reflections use the glass budget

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
    if (isCutoutHole(gm, mesh, mesh.indices[prim])) optixIgnoreIntersection();
}

extern "C" __global__ void __anyhit__shadow() {
    const GpuInstance& inst = params.instances[optixGetInstanceIndex()];
    const GpuMesh&     mesh = params.meshes[inst.mesh];
    const uint32_t     prim = optixGetPrimitiveIndex();
    const uint3        tri  = mesh.indices[prim];
    const GpuMaterial& gm   = params.materials[mesh.triMaterial[prim]];

    if (isCutoutHole(gm, mesh, tri)) {
        optixIgnoreIntersection();
        return;
    }
    if (gm.flags & MAT_THIN_GLASS) {
        const float2 b  = optixGetTriangleBarycentrics();
        const float2 uv = triangleUv(mesh, tri, b.x, b.y);
        const ShadingMaterial m = evalMaterial(gm, uv);
        const float3 p0 = mesh.positions[tri.x], p1 = mesh.positions[tri.y], p2 = mesh.positions[tri.z];
        const float3 Ng = normalize(xformVector(inst.normalToWorld, cross(p1 - p0, p2 - p0)));
        const float3 T  = thinGlassTransmittance(m, dot(Ng, optixGetWorldRayDirection()));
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
        return;
    }
    optixTerminateRay();  // opaque blocker
}

extern "C" __global__ void __miss__shadow() { optixSetPayload_3(1u); }
