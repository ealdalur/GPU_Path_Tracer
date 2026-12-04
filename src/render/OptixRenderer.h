#pragma once
// ============================================================================
//  OptiX path tracer host side
//   - OptiX context / OptiX-IR module / pipeline / SBT
//   - one compacted GAS (BLAS) per unique mesh + IAS (TLAS) over all instances
//   - batched progressive accumulation, AOV resolve, AI denoiser, tone mapping
// ============================================================================
#include "core/Camera.h"
#include "core/LoadProgress.h"
#include "core/RenderSettings.h"
#include "render/OptixDenoiserWrapper.h"
#include "scene/Scene.h"
#include "shaders/SharedTypes.h"

#include <cuda_runtime.h>
#include <optix.h>

#include <cstdint>
#include <string>
#include <vector>

namespace gpt {

// Minimal RAII device allocation.
struct DeviceBuffer {
    void*  ptr   = nullptr;
    size_t bytes = 0;

    DeviceBuffer() = default;
    ~DeviceBuffer() { free(); }
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    void alloc(size_t n);
    void free();
    void upload(const void* src, size_t n);
    template <typename T> void upload(const std::vector<T>& v) { upload(v.data(), v.size() * sizeof(T)); }
    CUdeviceptr dptr() const { return reinterpret_cast<CUdeviceptr>(ptr); }
    template <typename T> T* as() const { return static_cast<T*>(ptr); }
};

struct OptixMemoryStats {
    size_t blasBytes = 0, blasUncompactedBytes = 0, tlasBytes = 0, geometryBytes = 0, materialBytes = 0;
    size_t lightBytes = 0, frameBytes = 0, denoiserBytes = 0;
};

class OptixRenderer {
public:
    OptixRenderer();
    ~OptixRenderer();
    OptixRenderer(const OptixRenderer&)            = delete;
    OptixRenderer& operator=(const OptixRenderer&) = delete;

    void initialize();                     // OptiX context, module, pipeline, SBT, denoiser
    // BLAS/TLAS, geometry, materials, emissive triangles.  Reports BLAS progress if given.
    void buildScene(const Scene& scene, LoadProgress* progress = nullptr);
    void updateLighting(const Scene& scene, const RenderSettings& s);
    void resize(int width, int height);

    void resetAccumulation();
    // Traces 'spp' samples per pixel in a single optixLaunch. Returns GPU ms.
    float trace(const Camera& cam, const RenderSettings& s, int spp);
    void  resolve(const Camera& cam);      // accum -> beauty/albedo/normal
    void  denoise();                       // beauty -> denoised (requires resolve())
    void  present(uchar4* dst, const RenderSettings& s, bool preferDenoised);  // tone map -> RGBA8 (PBO)
    // Auto-exposure meter of the image present() would show (see core/AutoExposure.h).
    void  meter(bool preferDenoised, std::vector<float>& cells, int& gw, int& gh);
    // Bumped whenever the displayable image changes (resolve, denoise, reset).
    uint64_t imageVersion() const { return imageVersion_; }

    int      width() const { return width_; }
    int      height() const { return height_; }
    uint32_t sampleCount() const { return sampleCount_; }
    bool     hasDenoised() const { return denoisedValid_; }
    uint32_t denoisedSpp() const { return denoisedSpp_; }
    uint64_t lastLaunchRays() const { return lastRays_; }
    float    lastDenoiseMs() const { return lastDenoiseMs_; }
    const OptixMemoryStats&     memoryStats() const { return mem_; }
    const OptixDenoiserWrapper& denoiser() const { return denoiser_; }
    cudaStream_t stream() const { return stream_; }

private:
    void createModuleAndPipeline();
    void buildSbt();
    void buildAccelerationStructures(const Scene& scene, const std::vector<uint32_t>& meshGeometryFlags,
                                     LoadProgress* progress);
    void freeScene();
    void freeFrame();

    OptixDeviceContext context_  = nullptr;
    OptixModule        module_   = nullptr;
    OptixPipeline      pipeline_ = nullptr;
    OptixProgramGroup  raygenPG_ = nullptr;
    OptixProgramGroup  missPG_[RAY_TYPE_COUNT]{};
    OptixProgramGroup  hitPG_[RAY_TYPE_COUNT]{};
    OptixShaderBindingTable sbt_{};
    DeviceBuffer       raygenRecord_, missRecords_, hitRecords_;
    cudaStream_t       stream_ = nullptr;
    cudaEvent_t        evStart_ = nullptr, evStop_ = nullptr;

    // Scene
    std::vector<DeviceBuffer> gasBuffers_;
    std::vector<OptixTraversableHandle> gasHandles_;
    DeviceBuffer iasBuffer_, instanceBuffer_;
    OptixTraversableHandle tlas_ = 0;
    DeviceBuffer positions_, normals_, uvs_, indices_, triMaterial_, triLightLocal_;
    DeviceBuffer meshes_, instances_, materials_, textures_, triLights_, triLightCdf_;
    uint32_t     numTriLights_ = 0;
    DeviceBuffer localLights_;
    bool         warnedDistant_ = false;

    // Frame
    int          width_ = 0, height_ = 0;
    DeviceBuffer accumBeauty_, accumAlbedo_, accumNormal_;
    DeviceBuffer beauty_, albedo_, normal_, denoised_;
    DeviceBuffer rayCounts_, rayTotal_;
    DeviceBuffer launchParams_;
    LaunchParams params_{};
    uint32_t     sampleCount_   = 0;
    bool         denoisedValid_ = false;
    uint32_t     denoisedSpp_   = 0;
    bool         resolvedValid_ = false;
    uint64_t     lastRays_      = 0;
    float        lastDenoiseMs_ = 0.0f;
    uint64_t     imageVersion_  = 0;
    DeviceBuffer meterCells_;

    OptixDenoiserWrapper denoiser_;
    OptixMemoryStats     mem_;
};

}  // namespace gpt
