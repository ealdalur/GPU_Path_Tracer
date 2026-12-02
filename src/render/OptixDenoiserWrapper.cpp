#include "render/OptixDenoiserWrapper.h"

#include "core/OptixCheck.h"

#include <optix_denoiser_tiling.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cstdio>

namespace gpt {

namespace {
OptixImage2D makeImage(const void* ptr, uint32_t w, uint32_t h) {
    OptixImage2D img{};
    img.data               = reinterpret_cast<CUdeviceptr>(ptr);
    img.width              = w;
    img.height             = h;
    img.rowStrideInBytes   = w * sizeof(float4);
    img.pixelStrideInBytes = sizeof(float4);
    img.format             = OPTIX_PIXEL_FORMAT_FLOAT4;
    return img;
}
}  // namespace

OptixDenoiserWrapper::~OptixDenoiserWrapper() { destroy(); }

void OptixDenoiserWrapper::create(OptixDeviceContext context) {
    destroy();
    context_ = context;
    OptixDenoiserOptions opts{};
    opts.guideAlbedo  = 1;
    opts.guideNormal  = 1;
    opts.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
#if OPTIX_VERSION >= 90000
    // OptiX 9 deprecates OPTIX_DENOISER_MODEL_KIND_HDR and maps it to AOV internally.
    modelKind_          = OPTIX_DENOISER_MODEL_KIND_AOV;
    modelName_          = "AOV (HDR)";
    cameraSpaceNormals_ = false;
#else
    modelKind_          = OPTIX_DENOISER_MODEL_KIND_HDR;
    modelName_          = "HDR";
    cameraSpaceNormals_ = true;
#endif
    OPTIX_CHECK(optixDenoiserCreate(context_, modelKind_, &opts, &denoiser_));
}

void OptixDenoiserWrapper::freeBuffers() {
    for (CUdeviceptr* p : {&state_, &scratch_, &intensity_, &avgColor_, &auxScratch_}) {
        if (*p) cudaFree(reinterpret_cast<void*>(*p));
        *p = 0;
    }
    stateBytes_ = scratchBytes_ = auxScratchBytes_ = aux_bytes_ = 0;
}

void OptixDenoiserWrapper::destroy() {
    freeBuffers();
    if (denoiser_) optixDenoiserDestroy(denoiser_);
    denoiser_ = nullptr;
    width_ = height_ = 0;
}

void OptixDenoiserWrapper::setup(uint32_t width, uint32_t height, cudaStream_t stream) {
    if (!denoiser_) return;
    if (width == width_ && height == height_ && state_) return;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    freeBuffers();
    width_  = width;
    height_ = height;

    OptixDenoiserSizes full{};
    OPTIX_CHECK(optixDenoiserComputeMemoryResources(denoiser_, width, height, &full));

    size_t freeB = 0, totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    const size_t budget = freeB > kVramHeadroom ? freeB - kVramHeadroom : 0;

    OptixDenoiserSizes sizes = full;
    tiled_ = full.stateSizeInBytes + full.withoutOverlapScratchSizeInBytes > budget;
    uint32_t setupW = width, setupH = height;
    if (tiled_) {
        // Shrink the tile until state + scratch fit.
        uint32_t tile = 1024;
        for (; tile >= 128; tile /= 2) {
            OPTIX_CHECK(optixDenoiserComputeMemoryResources(denoiser_, tile, tile, &sizes));
            if (sizes.stateSizeInBytes + sizes.withOverlapScratchSizeInBytes <= budget) break;
        }
        tile     = std::max(tile, 128u);
        tileW_   = std::min(tile, width);
        tileH_   = std::min(tile, height);
        overlap_ = sizes.overlapWindowSizeInPixels;
        setupW   = tileW_ + 2 * overlap_;
        setupH   = tileH_ + 2 * overlap_;
        scratchBytes_ = sizes.withOverlapScratchSizeInBytes;
        std::printf("[denoiser] VRAM headroom low (%.0f MB free): tiled %ux%u (+%u overlap)\n",
                    double(freeB) / (1 << 20), tileW_, tileH_, overlap_);
    } else {
        tileW_ = width;
        tileH_ = height;
        overlap_ = 0;
        scratchBytes_ = sizes.withoutOverlapScratchSizeInBytes;
    }
    stateBytes_      = sizes.stateSizeInBytes;
    auxScratchBytes_ = std::max(full.computeIntensitySizeInBytes, full.computeAverageColorSizeInBytes);
    aux_bytes_       = auxScratchBytes_ + 4 * sizeof(float);

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&state_), stateBytes_));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&scratch_), scratchBytes_));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&auxScratch_), std::max<size_t>(auxScratchBytes_, 16)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&intensity_), sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&avgColor_), 3 * sizeof(float)));

    OPTIX_CHECK(optixDenoiserSetup(denoiser_, stream, setupW, setupH, state_, stateBytes_, scratch_, scratchBytes_));
}

void OptixDenoiserWrapper::denoise(cudaStream_t stream, const float4* beauty, const float4* albedo,
                                   const float4* normal, float4* output) {
    if (!ready()) return;
    OptixDenoiserLayer layer{};
    layer.input  = makeImage(beauty, width_, height_);
    layer.output = makeImage(output, width_, height_);
    layer.type   = OPTIX_DENOISER_AOV_TYPE_BEAUTY;

    OptixDenoiserGuideLayer guide{};
    guide.albedo = makeImage(albedo, width_, height_);
    guide.normal = makeImage(normal, width_, height_);

    // Whole-image statistics so tiles share one auto-exposure.
    OPTIX_CHECK(optixDenoiserComputeIntensity(denoiser_, stream, &layer.input, intensity_, auxScratch_, auxScratchBytes_));
    OptixDenoiserParams params{};
    params.hdrIntensity = intensity_;
    params.blendFactor  = 0.0f;
    if (modelKind_ == OPTIX_DENOISER_MODEL_KIND_AOV) {
        OPTIX_CHECK(optixDenoiserComputeAverageColor(denoiser_, stream, &layer.input, avgColor_, auxScratch_, auxScratchBytes_));
        params.hdrAverageColor = avgColor_;
    }

    if (tiled_) {
        OPTIX_CHECK(optixUtilDenoiserInvokeTiled(denoiser_, stream, &params, state_, stateBytes_, &guide, &layer, 1,
                                                 scratch_, scratchBytes_, overlap_, tileW_, tileH_));
    } else {
        OPTIX_CHECK(optixDenoiserInvoke(denoiser_, stream, &params, state_, stateBytes_, &guide, &layer, 1, 0, 0,
                                        scratch_, scratchBytes_));
    }
}

}  // namespace gpt
