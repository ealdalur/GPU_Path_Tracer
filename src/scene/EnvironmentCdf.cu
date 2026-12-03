// GPU construction of the environment importance-sampling distribution.
#include "scene/EnvironmentCdf.h"

#include "core/CudaCheck.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace gpt {
namespace {

constexpr int   kRowThreads  = 256;
constexpr int   kMargThreads = 1024;
constexpr float kPiF         = 3.14159265358979323846f;

__device__ __forceinline__ float lumOf(float4 c) {
    const float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    return isfinite(l) ? fmaxf(l, 0.0f) : 0.0f;
}

// Block-wide inclusive scan of one double per thread (Hillis-Steele).
template <int N>
__device__ void blockInclusiveScan(double* s) {
    const int tid = threadIdx.x;
    for (int off = 1; off < N; off <<= 1) {
        const double v = tid >= off ? s[tid - off] : 0.0;
        __syncthreads();
        s[tid] += v;
        __syncthreads();
    }
}

// One block per row: func, conditional CDF and row integral.
__global__ void rowCdfKernel(const float4* __restrict__ px, int W, int H, float* func, float* condCdf, float* rowIntegral) {
    __shared__ double partial[kRowThreads];
    const int y   = blockIdx.x;
    const int tid = threadIdx.x;
    const float sinTheta = sinf(kPiF * (float(y) + 0.5f) / float(H));

    const int per = (W + kRowThreads - 1) / kRowThreads;
    const int x0  = min(tid * per, W);
    const int x1  = min(x0 + per, W);

    float* frow = func + size_t(y) * W;
    double s = 0.0;
    for (int x = x0; x < x1; ++x) {
        const float f = lumOf(px[size_t(y) * W + x]) * sinTheta;
        frow[x] = f;
        s += f;
    }
    partial[tid] = s;
    __syncthreads();
    blockInclusiveScan<kRowThreads>(partial);

    const double total = partial[kRowThreads - 1];
    double run = tid > 0 ? partial[tid - 1] : 0.0;
    float* cdf = condCdf + size_t(y) * (W + 1);
    if (tid == 0) cdf[0] = 0.0f;
    for (int x = x0; x < x1; ++x) {
        run += frow[x];
        cdf[x + 1] = total > 0.0 ? float(run / total) : float(x + 1) / float(W);
    }
    if (x1 == W && x1 > x0) cdf[W] = 1.0f;
    if (tid == 0) rowIntegral[y] = float(total / double(W));
}

// Single block: marginal CDF over rows.
__global__ void marginalCdfKernel(const float* rowIntegral, int H, float* margCdf, float* margIntegral) {
    __shared__ double partial[kMargThreads];
    const int tid = threadIdx.x;
    const int per = (H + kMargThreads - 1) / kMargThreads;
    const int y0  = min(tid * per, H);
    const int y1  = min(y0 + per, H);
    double s = 0.0;
    for (int y = y0; y < y1; ++y) s += rowIntegral[y];
    partial[tid] = s;
    __syncthreads();
    blockInclusiveScan<kMargThreads>(partial);
    const double total = partial[kMargThreads - 1];
    double run = tid > 0 ? partial[tid - 1] : 0.0;
    if (tid == 0) margCdf[0] = 0.0f;
    for (int y = y0; y < y1; ++y) {
        run += rowIntegral[y];
        margCdf[y + 1] = total > 0.0 ? float(run / total) : float(y + 1) / float(H);
    }
    if (y1 == H && y1 > y0) margCdf[H] = 1.0f;
    if (tid == 0) *margIntegral = float(total / double(H));
}

glm::vec3 latLongDir(float u, float v) {
    const float theta = v * kPiF;
    const float phi   = u * 2.0f * kPiF - 0.5f * kPiF;
    return glm::vec3(std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi));
}

}  // namespace

void buildEnvironmentCdf(const float* hostRgba, int W, int H, EnvironmentLight& env) {
    const size_t n = size_t(W) * size_t(H);
    float4* dPixels = nullptr;
    float*  dMargInt = nullptr;
    CUDA_CHECK(cudaMalloc(&dPixels, n * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(dPixels, hostRgba, n * sizeof(float4), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&env.dFunc, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&env.dCondCdf, size_t(W + 1) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&env.dRowIntegral, size_t(H) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&env.dMargCdf, size_t(H + 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dMargInt, sizeof(float)));

    rowCdfKernel<<<H, kRowThreads>>>(dPixels, W, H, env.dFunc, env.dCondCdf, env.dRowIntegral);
    CUDA_CHECK(cudaGetLastError());
    marginalCdfKernel<<<1, kMargThreads>>>(env.dRowIntegral, H, env.dMargCdf, dMargInt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&env.margIntegral, dMargInt, sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(dMargInt));
    CUDA_CHECK(cudaFree(dPixels));
}

void computeEnvironmentStats(const float* px, int W, int H, EnvironmentLight& env) {
    auto lum = [](const float* p) { return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]; };
    const size_t n = size_t(W) * size_t(H);

    // Brightest texel and solid-angle weighted mean luminance.
    size_t best = 0;
    float  bestLum = -1.0f;
    double meanLum = 0.0, wsum = 0.0;
    for (int y = 0; y < H; ++y) {
        const float sinT = std::sin(kPiF * (y + 0.5f) / H);
        for (int x = 0; x < W; ++x) {
            const size_t i = size_t(y) * W + x;
            const float  l = lum(px + i * 4);
            if (l > bestLum) { bestLum = l; best = i; }
            meanLum += double(l) * sinT;
            wsum += sinT;
        }
    }
    meanLum /= std::max(wsum, 1e-9);
    env.sunDirLocal = latLongDir((float(best % W) + 0.5f) / W, (float(best / W) + 0.5f) / H);

    // Where a soft, painted-in sun sits when the texture has no sharp disc (diagnostics only):
    // the texel at least 3 degrees above the world horizon that is brightest relative to the
    // mean of its texture row, which takes out the sky's smooth horizon-to-zenith gradient.
    {
        const float minUp = std::sin(3.0f * kPiF / 180.0f);
        float  peak = 0.0f;
        size_t at   = 0;
        for (int y = 0; y < H; ++y) {
            double rowSum = 0.0;
            for (int x = 0; x < W; ++x) rowSum += lum(px + (size_t(y) * W + x) * 4);
            const float rowMean = float(rowSum / W);
            if (rowMean <= 0.0f) continue;
            for (int x = 0; x < W; ++x) {
                const glm::vec3 d = env.localToWorld * latLongDir((x + 0.5f) / W, (y + 0.5f) / H);
                if (d.y < minUp) continue;
                const size_t i = size_t(y) * W + x;
                const float  r = lum(px + i * 4) / rowMean;
                if (r > peak) { peak = r; at = i; }
            }
        }
        env.skyPeakDirLocal = latLongDir((float(at % W) + 0.5f) / W, (float(at / W) + 0.5f) / H);
        env.skyPeakRatio    = peak;
    }

    // A "sun" exists if the peak is far above the mean sky.
    const bool  hasSun = bestLum > 50.0f * float(meanLum) && bestLum > 0.0f;
    const float sunThreshold = hasSun ? 0.05f * bestLum : std::numeric_limits<float>::max();
    const float texelSolid = (2.0f * kPiF / W) * (kPiF / H);

    glm::dvec3 sunSum(0.0), upSum(0.0), loSum(0.0);
    double sunSolid = 0.0, upW = 0.0, loW = 0.0;
    for (int y = 0; y < H; ++y) {
        const float sinT = std::sin(kPiF * (y + 0.5f) / H);
        const float dOmega = texelSolid * sinT;
        const bool upper = (y + 0.5f) / H < 0.5f;
        for (int x = 0; x < W; ++x) {
            const float* p = px + (size_t(y) * W + x) * 4;
            const glm::dvec3 c(p[0], p[1], p[2]);
            if (lum(p) >= sunThreshold) {
                sunSum += c * double(dOmega);
                sunSolid += dOmega;
            } else if (upper) {
                upSum += c * double(dOmega);
                upW += dOmega;
            } else {
                loSum += c * double(dOmega);
                loW += dOmega;
            }
        }
    }
    env.sunSolidAngle = float(sunSolid);
    env.sunRadiance   = sunSolid > 0.0 ? glm::vec3(sunSum / sunSolid) : glm::vec3(0.0f);
    env.avgUpper      = upW > 0.0 ? glm::vec3(upSum / upW) : glm::vec3(0.0f);
    env.avgLower      = loW > 0.0 ? glm::vec3(loSum / loW) : glm::vec3(0.0f);
    (void)n;
}

std::vector<float> makeProceduralSky(int W, int H, const glm::vec3& sunDirIn, float sunRadiance) {
    std::vector<float> px(size_t(W) * H * 4);
    const glm::vec3 sunDir = glm::normalize(sunDirIn);
    const float sunCos = std::cos(glm::radians(0.53f * 0.5f) * 4.0f);  // slightly enlarged disc for low-res maps
    const glm::vec3 zenith(0.20f, 0.42f, 0.95f), horizon(0.85f, 0.90f, 1.0f), ground(0.18f, 0.16f, 0.14f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const glm::vec3 d = latLongDir((x + 0.5f) / W, (y + 0.5f) / H);
            glm::vec3 c;
            if (d.y >= 0.0f) {
                const float t = std::pow(1.0f - d.y, 3.0f);
                c = glm::mix(zenith, horizon, t);
                const float mu = glm::dot(d, sunDir);
                c += glm::vec3(1.0f, 0.85f, 0.6f) * (0.6f * std::pow(std::max(mu, 0.0f), 32.0f));  // aureole
                if (mu > sunCos) c += glm::vec3(1.0f, 0.95f, 0.85f) * sunRadiance;
            } else {
                c = glm::mix(horizon * 0.5f, ground, std::min(1.0f, -d.y * 4.0f));
            }
            float* p = &px[(size_t(y) * W + x) * 4];
            p[0] = c.x; p[1] = c.y; p[2] = c.z; p[3] = 1.0f;
        }
    }
    return px;
}

}  // namespace gpt
