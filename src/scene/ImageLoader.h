#pragma once
// OpenImageIO -> pinned host staging (cudaMallocHost) -> cudaArray_t / cudaTextureObject_t
#include "scene/Scene.h"

#include <memory>
#include <string>

namespace gpt {

// Re-usable page-locked staging buffer.  Grows on demand, never shrinks.
class PinnedStaging {
public:
    // pinned = false uses ordinary (pageable) memory, e.g. for per-thread scratch buffers.
    explicit PinnedStaging(bool pinned = true) : pinned_(pinned) {}
    ~PinnedStaging();
    PinnedStaging(const PinnedStaging&)            = delete;
    PinnedStaging& operator=(const PinnedStaging&) = delete;

    void*  get(size_t bytes);
    size_t capacity() const { return capacity_; }

private:
    void   release();
    bool   pinned_   = true;
    void*  ptr_      = nullptr;
    size_t capacity_ = 0;
};

// GPU layout of a texture as loadTextureImage() would store it (header-only query).
struct TextureInfo {
    int width = 0, height = 0;      // source resolution
    int gpuChannels = 4;            // 1, 2 or 4
    int bitsPerChannel = 8;         // 8 or 16
    size_t bytesAt(int w, int h) const { return size_t(w) * size_t(h) * size_t(gpuChannels) * size_t(bitsPerChannel / 8); }
};

// Channel/bit-depth rule shared by the planner and the loader.
void textureGpuLayout(int srcChannels, bool is8bit, bool srgb, int& gpuChannels, int& bitsPerChannel);
// Resolution after repeated 2x halving until max(w, h) <= maxDimension (0 = unlimited).
void downscaledSize(int width, int height, int maxDimension, int& outWidth, int& outHeight);
// Resolution of the GL navigation preview for a texture of the given size.
void previewSize(int width, int height, int previewMax, int& outWidth, int& outHeight);
// Reads only the image header (cheap) - used to plan the VRAM texture budget.
bool queryTextureInfo(const std::string& path, bool srgb, TextureInfo& info, std::string& err);

// 8/16-bit PBR texture. Colour textures (srgb=true) are uploaded as uchar4 with
// hardware sRGB->linear decode; 16-bit colour is linearised on the CPU (the
// texture unit only decodes 8-bit sRGB).  Data textures keep 1, 2 or 4 channels.
// Images larger than 'maxDimension' (0 = no limit) are box-downsampled by powers of
// two (8-bit colour in linear light).  'sourceChannels' receives the file's channel count.
std::unique_ptr<GpuImage> loadTextureImage(const std::string& path, bool srgb, int maxDimension, int previewMaxSize,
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
