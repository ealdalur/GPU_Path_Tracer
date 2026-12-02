#pragma once
// Minimal float2/float3/float4 vector math for OptiX device code.
#include <cuda_runtime.h>
#include <stdint.h>

#define GPT_INLINE __forceinline__ __device__

namespace gpt {

constexpr float kPi      = 3.14159265358979323846f;
constexpr float kTwoPi   = 6.28318530717958647692f;
constexpr float kInvPi   = 0.31830988618379067154f;
constexpr float kInv2Pi  = 0.15915494309189533577f;
constexpr float kInv4Pi  = 0.07957747154594766788f;
constexpr float kPiOver2 = 1.57079632679489661923f;

GPT_INLINE float clampf(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
GPT_INLINE float saturate(float x) { return clampf(x, 0.0f, 1.0f); }
GPT_INLINE float lerpf(float a, float b, float t) { return a + (b - a) * t; }
GPT_INLINE float sqr(float x) { return x * x; }
GPT_INLINE float safeSqrt(float x) { return sqrtf(fmaxf(x, 0.0f)); }

// ---- float2 -----------------------------------------------------------------
GPT_INLINE float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
GPT_INLINE float2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
GPT_INLINE float2 operator*(float2 a, float s) { return make_float2(a.x * s, a.y * s); }
GPT_INLINE float2 operator*(float s, float2 a) { return make_float2(a.x * s, a.y * s); }

// ---- float3 -----------------------------------------------------------------
GPT_INLINE float3 f3(float s) { return make_float3(s, s, s); }
GPT_INLINE float3 f3(float4 v) { return make_float3(v.x, v.y, v.z); }
GPT_INLINE float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
GPT_INLINE float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
GPT_INLINE float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
GPT_INLINE float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
GPT_INLINE float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
GPT_INLINE float3 operator*(float s, float3 a) { return make_float3(a.x * s, a.y * s, a.z * s); }
GPT_INLINE float3 operator/(float3 a, float s) { const float r = 1.0f / s; return a * r; }
GPT_INLINE float3 operator/(float3 a, float3 b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
GPT_INLINE void operator+=(float3& a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
GPT_INLINE void operator*=(float3& a, float3 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; }
GPT_INLINE void operator*=(float3& a, float s) { a.x *= s; a.y *= s; a.z *= s; }

GPT_INLINE float  dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
GPT_INLINE float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
GPT_INLINE float  length(float3 a) { return sqrtf(dot(a, a)); }
GPT_INLINE float3 normalize(float3 a) {
    const float l2 = dot(a, a);
    return l2 > 0.0f ? a * rsqrtf(l2) : make_float3(0.f, 0.f, 1.f);
}
GPT_INLINE float3 lerp(float3 a, float3 b, float t) { return a + (b - a) * t; }
GPT_INLINE float3 fmaxf3(float3 a, float b) { return make_float3(fmaxf(a.x, b), fmaxf(a.y, b), fmaxf(a.z, b)); }
GPT_INLINE float3 fminf3(float3 a, float b) { return make_float3(fminf(a.x, b), fminf(a.y, b), fminf(a.z, b)); }
GPT_INLINE float  maxComp(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
GPT_INLINE float  luminance(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
GPT_INLINE bool   isBlack(float3 c) { return c.x <= 0.0f && c.y <= 0.0f && c.z <= 0.0f; }
GPT_INLINE bool   isFinite3(float3 c) { return isfinite(c.x) && isfinite(c.y) && isfinite(c.z); }
GPT_INLINE float3 reflect(float3 i, float3 n) { return i - n * (2.0f * dot(i, n)); }
GPT_INLINE float3 faceForward(float3 n, float3 v) { return dot(n, v) < 0.0f ? -n : n; }

// ---- 3x4 row-major affine transforms ----------------------------------------
GPT_INLINE float3 xformPoint(const float4 m[3], float3 p) {
    return make_float3(m[0].x * p.x + m[0].y * p.y + m[0].z * p.z + m[0].w,
                       m[1].x * p.x + m[1].y * p.y + m[1].z * p.z + m[1].w,
                       m[2].x * p.x + m[2].y * p.y + m[2].z * p.z + m[2].w);
}
GPT_INLINE float3 xformVector(const float4 m[3], float3 v) {
    return make_float3(m[0].x * v.x + m[0].y * v.y + m[0].z * v.z,
                       m[1].x * v.x + m[1].y * v.y + m[1].z * v.z,
                       m[2].x * v.x + m[2].y * v.y + m[2].z * v.z);
}

// ---- Orthonormal basis (Duff et al. 2017) -----------------------------------
struct Frame {
    float3 t, b, n;
    GPT_INLINE static Frame fromNormal(float3 n) {
        Frame f;
        f.n = n;
        const float s = copysignf(1.0f, n.z);
        const float a = -1.0f / (s + n.z);
        const float bb = n.x * n.y * a;
        f.t = make_float3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
        f.b = make_float3(bb, s + n.y * n.y * a, -n.y);
        return f;
    }
    GPT_INLINE static Frame fromNormalTangent(float3 n, float3 tangent) {
        Frame f;
        f.n = n;
        float3 t = tangent - n * dot(n, tangent);
        const float l2 = dot(t, t);
        if (l2 < 1e-10f) return fromNormal(n);
        f.t = t * rsqrtf(l2);
        f.b = cross(n, f.t);
        return f;
    }
    GPT_INLINE float3 toLocal(float3 v) const { return make_float3(dot(v, t), dot(v, b), dot(v, n)); }
    GPT_INLINE float3 toWorld(float3 v) const { return t * v.x + b * v.y + n * v.z; }
};

// Robust self-intersection avoidance (Wächter & Binder, Ray Tracing Gems ch. 6).
GPT_INLINE float3 offsetRay(float3 p, float3 n) {
    constexpr float kOrigin = 1.0f / 32.0f, kFloatScale = 1.0f / 65536.0f, kIntScale = 256.0f;
    const int3 of = make_int3(int(kIntScale * n.x), int(kIntScale * n.y), int(kIntScale * n.z));
    const float3 pi = make_float3(__int_as_float(__float_as_int(p.x) + ((p.x < 0) ? -of.x : of.x)),
                                  __int_as_float(__float_as_int(p.y) + ((p.y < 0) ? -of.y : of.y)),
                                  __int_as_float(__float_as_int(p.z) + ((p.z < 0) ? -of.z : of.z)));
    return make_float3(fabsf(p.x) < kOrigin ? p.x + kFloatScale * n.x : pi.x,
                       fabsf(p.y) < kOrigin ? p.y + kFloatScale * n.y : pi.y,
                       fabsf(p.z) < kOrigin ? p.z + kFloatScale * n.z : pi.z);
}

GPT_INLINE float powerHeuristic(float pdfA, float pdfB) {
    const float a = pdfA * pdfA, b = pdfB * pdfB;
    return (a + b) > 0.0f ? a / (a + b) : 0.0f;
}

}  // namespace gpt
