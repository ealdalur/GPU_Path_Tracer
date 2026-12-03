#include "render/PostProcess.h"

#include "core/CudaCheck.h"

#include <algorithm>

namespace gpt {
namespace {

__device__ __forceinline__ float3 mul3(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

__global__ void resolveKernel(const float4* __restrict__ accB, const float4* __restrict__ accA,
                              const float4* __restrict__ accN, float4* outB, float4* outA, float4* outN, int n,
                              bool camSpace, float3 R, float3 U, float3 F) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 b = accB[i];
    const float inv = b.w > 0.0f ? 1.0f / b.w : 0.0f;
    outB[i] = make_float4(b.x * inv, b.y * inv, b.z * inv, 1.0f);
    const float4 a = accA[i];
    outA[i] = make_float4(fminf(a.x * inv, 1.0f), fminf(a.y * inv, 1.0f), fminf(a.z * inv, 1.0f), 1.0f);
    float3 nn = make_float3(accN[i].x, accN[i].y, accN[i].z);
    const float l2 = dot3(nn, nn);
    nn = l2 > 1e-12f ? mul3(nn, rsqrtf(l2)) : make_float3(0.f, 0.f, 0.f);
    if (camSpace) nn = make_float3(dot3(nn, R), dot3(nn, U), -dot3(nn, F));
    outN[i] = make_float4(nn.x, nn.y, nn.z, 0.0f);
}

// ---- Tone mapping -------------------------------------------------------------
// ACES fitted (Stephen Hill): sRGB -> AP1-ish RRT/ODT fit.
__device__ float3 acesFitted(float3 c) {
    const float3 v = make_float3(0.59719f * c.x + 0.35458f * c.y + 0.04823f * c.z,
                                 0.07600f * c.x + 0.90834f * c.y + 0.01566f * c.z,
                                 0.02840f * c.x + 0.13383f * c.y + 0.83777f * c.z);
    auto rrt = [](float x) {
        const float a = x * (x + 0.0245786f) - 0.000090537f;
        const float b = x * (0.983729f * x + 0.4329510f) + 0.238081f;
        return a / b;
    };
    const float3 r = make_float3(rrt(v.x), rrt(v.y), rrt(v.z));
    return make_float3(1.60475f * r.x - 0.53108f * r.y - 0.07367f * r.z,
                       -0.10208f * r.x + 1.10813f * r.y - 0.00605f * r.z,
                       -0.00327f * r.x - 0.07276f * r.y + 1.07602f * r.z);
}

// AgX (Troy Sobotka), minimal polynomial approximation (B. Wrensch).
__device__ float agxContrast(float x) {
    const float x2 = x * x, x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
}
__device__ float3 agx(float3 c) {
    const float minEv = -12.47393f, maxEv = 4.026069f;
    float3 v = make_float3(0.842479062253094f * c.x + 0.0784335999999992f * c.y + 0.0792237451477643f * c.z,
                           0.0423282422610123f * c.x + 0.878468636469772f * c.y + 0.0791661274605434f * c.z,
                           0.0423756549057051f * c.x + 0.0784336f * c.y + 0.879142973793104f * c.z);
    auto enc = [&](float x) {
        x = fminf(fmaxf(log2f(fmaxf(x, 1e-10f)), minEv), maxEv);
        return agxContrast((x - minEv) / (maxEv - minEv));
    };
    v = make_float3(enc(v.x), enc(v.y), enc(v.z));
    float3 o = make_float3(1.19687900512017f * v.x - 0.0980208811401368f * v.y - 0.0990297440797205f * v.z,
                           -0.0528968517574562f * v.x + 1.15190312990417f * v.y - 0.0989611768448433f * v.z,
                           -0.0529716355144438f * v.x - 0.0980434501171241f * v.y + 1.15107367264116f * v.z);
    o = make_float3(powf(fmaxf(o.x, 0.f), 2.2f), powf(fmaxf(o.y, 0.f), 2.2f), powf(fmaxf(o.z, 0.f), 2.2f));
    return o;
}

__device__ float srgbOetf(float x) {
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    return x <= 0.0031308f ? 12.92f * x : 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

__global__ void tonemapKernel(const float4* __restrict__ src, uchar4* dst, int n, float exposure, int op) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 s = src[i];
    float3 c = make_float3(s.x * exposure, s.y * exposure, s.z * exposure);
    if (!isfinite(c.x) || !isfinite(c.y) || !isfinite(c.z)) c = make_float3(1.f, 0.f, 1.f);
    c = make_float3(fmaxf(c.x, 0.f), fmaxf(c.y, 0.f), fmaxf(c.z, 0.f));
    if (op == 0) c = acesFitted(c);
    else if (op == 1) c = agx(c);
    dst[i] = make_uchar4((unsigned char)(srgbOetf(c.x) * 255.0f + 0.5f), (unsigned char)(srgbOetf(c.y) * 255.0f + 0.5f),
                         (unsigned char)(srgbOetf(c.z) * 255.0f + 0.5f), 255);
}

__global__ void reduceKernel(const uint32_t* __restrict__ counts, int n, unsigned long long* total) {
    __shared__ unsigned long long s[256];
    unsigned long long acc = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) acc += counts[i];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(total, s[0]);
}

// One block per meter cell: mean linear luminance (Rec.709 Y) of the cell's pixels.
__global__ void meterKernel(const float4* __restrict__ src, int w, int h, float* cells, int gw, int gh) {
    const int cx = blockIdx.x, cy = blockIdx.y;
    const int x0 = cx * w / gw, x1 = (cx + 1) * w / gw, y0 = cy * h / gh, y1 = (cy + 1) * h / gh;
    const int cw = x1 - x0, n = cw * (y1 - y0);
    float acc = 0.0f;
    int   cnt = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float4 c = src[size_t(y0 + i / cw) * w + x0 + i % cw];
        const float  y = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        if (isfinite(y)) {
            acc += fmaxf(y, 0.0f);
            ++cnt;
        }
    }
    __shared__ float sAcc[256];
    __shared__ int   sCnt[256];
    sAcc[threadIdx.x] = acc;
    sCnt[threadIdx.x] = cnt;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            sAcc[threadIdx.x] += sAcc[threadIdx.x + off];
            sCnt[threadIdx.x] += sCnt[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) cells[cy * gw + cx] = sCnt[0] > 0 ? sAcc[0] / float(sCnt[0]) : -1.0f;
}

// Lat-long resample (box filter of 4 x 4 bilinear taps per output texel), row 0 = top.
__global__ void resampleLatLongKernel(cudaTextureObject_t tex, float4* dst, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) {
            const float4 c = tex2D<float4>(tex, (x + (i + 0.5f) * 0.25f) / w, (y + (j + 0.5f) * 0.25f) / h);
            acc.x += c.x;
            acc.y += c.y;
            acc.z += c.z;
        }
    dst[size_t(y) * w + x] = make_float4(acc.x / 16.f, acc.y / 16.f, acc.z / 16.f, 1.f);
}

int blocksFor(int n, int t) { return (n + t - 1) / t; }

}  // namespace

void launchResolve(const float4* accBeauty, const float4* accAlbedo, const float4* accNormal, float4* outBeauty,
                   float4* outAlbedo, float4* outNormal, int width, int height, bool cameraSpaceNormals,
                   float3 camRight, float3 camUp, float3 camForward, cudaStream_t stream) {
    const int n = width * height;
    resolveKernel<<<blocksFor(n, 256), 256, 0, stream>>>(accBeauty, accAlbedo, accNormal, outBeauty, outAlbedo,
                                                         outNormal, n, cameraSpaceNormals, camRight, camUp, camForward);
    CUDA_CHECK(cudaGetLastError());
}

void launchTonemap(const float4* src, uchar4* dst, int width, int height, float exposureEV, int toneMapper,
                   cudaStream_t stream) {
    const int n = width * height;
    tonemapKernel<<<blocksFor(n, 256), 256, 0, stream>>>(src, dst, n, exp2f(exposureEV), toneMapper);
    CUDA_CHECK(cudaGetLastError());
}

void launchMeterLuminance(const float4* src, int width, int height, float* cells, int gw, int gh, cudaStream_t stream) {
    meterKernel<<<dim3(gw, gh), 256, 0, stream>>>(src, width, height, cells, gw, gh);
    CUDA_CHECK(cudaGetLastError());
}

void launchResampleLatLong(cudaTextureObject_t tex, float4* dst, int width, int height, cudaStream_t stream) {
    const dim3 block(16, 16), grid((width + 15) / 16, (height + 15) / 16);
    resampleLatLongKernel<<<grid, block, 0, stream>>>(tex, dst, width, height);
    CUDA_CHECK(cudaGetLastError());
}

void launchReduceRayCounts(const uint32_t* counts, int n, unsigned long long* total, cudaStream_t stream) {
    const int blocks = std::min(blocksFor(n, 256), 1024);
    reduceKernel<<<blocks, 256, 0, stream>>>(counts, n, total);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace gpt
