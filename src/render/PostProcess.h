#pragma once
// CUDA post-process kernels: accumulation resolve, tone mapping, ray-count reduction.
#include <cuda_runtime.h>
#include <stdint.h>

namespace gpt {

// accum (running sums, w = sample count) -> averaged beauty / albedo / normal for
// display and the OptiX denoiser. If cameraSpaceNormals, normals are expressed in
// the camera frame (required by the legacy HDR/LDR denoiser models).
void launchResolve(const float4* accBeauty, const float4* accAlbedo, const float4* accNormal, float4* outBeauty,
                   float4* outAlbedo, float4* outNormal, int width, int height, bool cameraSpaceNormals,
                   float3 camRight, float3 camUp, float3 camForward, cudaStream_t stream);

// Exposure (2^EV) + ACES Filmic / AgX / linear, sRGB OETF -> RGBA8.
void launchTonemap(const float4* src, uchar4* dst, int width, int height, float exposureEV, int toneMapper,
                   cudaStream_t stream);

// Auto-exposure meter: mean linear luminance of each cell of a gw x gh grid (-1 = no valid pixel).
void launchMeterLuminance(const float4* src, int width, int height, float* cells, int gw, int gh, cudaStream_t stream);

// Resamples a float4 lat-long texture (normalised coords) to width x height texels, row 0 = top.
void launchResampleLatLong(cudaTextureObject_t tex, float4* dst, int width, int height, cudaStream_t stream);

// Sum per-pixel ray counts into *total (accumulates; zero it beforehand).
void launchReduceRayCounts(const uint32_t* counts, int n, unsigned long long* total, cudaStream_t stream);

}  // namespace gpt
