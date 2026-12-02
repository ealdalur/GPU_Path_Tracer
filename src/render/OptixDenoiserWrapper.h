#pragma once
// OptiX AI denoiser (HDR/AOV model) with albedo + normal guide layers.
// Falls back to tiled denoising (optixUtilDenoiserInvokeTiled) automatically when
// the full-frame state + scratch would not fit into the free VRAM headroom.
#include <cuda_runtime.h>
#include <optix.h>

#include <cstddef>
#include <cstdint>

namespace gpt {

class OptixDenoiserWrapper {
public:
    OptixDenoiserWrapper() = default;
    ~OptixDenoiserWrapper();
    OptixDenoiserWrapper(const OptixDenoiserWrapper&)            = delete;
    OptixDenoiserWrapper& operator=(const OptixDenoiserWrapper&) = delete;

    void create(OptixDeviceContext context);
    void destroy();

    // (Re)allocates state/scratch for the given frame size.
    void setup(uint32_t width, uint32_t height, cudaStream_t stream);

    // All images are tightly packed float4, width x height.
    void denoise(cudaStream_t stream, const float4* beauty, const float4* albedo, const float4* normal, float4* output);

    bool     ready() const { return denoiser_ != nullptr && width_ > 0; }
    bool     tiled() const { return tiled_; }
    uint32_t tileSize() const { return tileW_; }
    size_t   memoryBytes() const { return stateBytes_ + scratchBytes_ + aux_bytes_; }
    // Legacy HDR/LDR models (OptiX < 9) expect camera-space normals; AOV expects world space.
    bool     wantsCameraSpaceNormals() const { return cameraSpaceNormals_; }
    const char* modelName() const { return modelName_; }

    // Headroom kept free for the path tracer when deciding on tiling.
    static constexpr size_t kVramHeadroom = size_t(512) << 20;

private:
    void freeBuffers();

    OptixDeviceContext context_  = nullptr;
    OptixDenoiser      denoiser_ = nullptr;
    OptixDenoiserModelKind modelKind_{};
    const char*        modelName_ = "";
    bool               cameraSpaceNormals_ = false;

    uint32_t    width_ = 0, height_ = 0;
    bool        tiled_ = false;
    uint32_t    tileW_ = 0, tileH_ = 0, overlap_ = 0;
    CUdeviceptr state_ = 0, scratch_ = 0, intensity_ = 0, avgColor_ = 0, auxScratch_ = 0;
    size_t      stateBytes_ = 0, scratchBytes_ = 0, auxScratchBytes_ = 0, aux_bytes_ = 0;
};

}  // namespace gpt
