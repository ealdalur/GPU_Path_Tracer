#pragma once
// OpenImageIO -> pinned host staging (cudaMallocHost) -> cudaArray_t / cudaTextureObject_t
#include "scene/Scene.h"

#include <memory>
#include <string>

namespace gpt {

// Re-usable page-locked staging buffer.  Grows on demand, never shrinks.
class PinnedStaging {
public:
    PinnedStaging() = default;
    ~PinnedStaging();
    PinnedStaging(const PinnedStaging&)            = delete;
    PinnedStaging& operator=(const PinnedStaging&) = delete;

    void*  get(size_t bytes);
    size_t capacity() const { return capacity_; }

private:
    void*  ptr_      = nullptr;
    size_t capacity_ = 0;
};

// 8/16-bit PBR texture. Colour textures (srgb=true) are uploaded as uchar4 with
// hardware sRGB->linear decode; 16-bit colour is linearised on the CPU (the
// texture unit only decodes 8-bit sRGB).  Data textures keep 1, 2 or 4 channels.
// 'sourceChannels' receives the channel count of the file.
std::unique_ptr<GpuImage> loadTextureImage(const std::string& path, bool srgb, int previewMaxSize,
                                           PinnedStaging& staging, int& sourceChannels, std::string& err);

// 32-bit float RGBA equirectangular HDR (.exr/.hdr) uploaded as float4.
// On success *hostPixels points to the RGBA float data in 'staging' (valid until
// the staging buffer is reused).
std::unique_ptr<GpuImage> loadEnvironmentImage(const std::string& path, PinnedStaging& staging,
                                               const float** hostPixels, std::string& err);

// Upload an in-memory float RGBA image as an environment texture.
std::unique_ptr<GpuImage> createFloatImage(const float* rgba, int width, int height, const std::string& name);

// Write a tightly-packed RGBA8 image (PNG/JPG/EXR... chosen by extension).
bool writeImageRGBA8(const std::string& path, const uint8_t* rgba, int width, int height, bool flipY,
                     std::string& err);

}  // namespace gpt
