#include "scene/ImageLoader.h"

#include "core/CudaCheck.h"

#include <OpenImageIO/imageio.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace gpt {

// ---------------------------------------------------------------------------
PinnedStaging::~PinnedStaging() {
    if (ptr_) cudaFreeHost(ptr_);
}

void* PinnedStaging::get(size_t bytes) {
    if (bytes > capacity_) {
        if (ptr_) CUDA_CHECK(cudaFreeHost(ptr_));
        ptr_ = nullptr;
        const size_t newCap = std::max(bytes, capacity_ + capacity_ / 2);
        CUDA_CHECK(cudaMallocHost(&ptr_, newCap));
        capacity_ = newCap;
    }
    return ptr_;
}

namespace {

float srgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }

const std::vector<uint16_t>& srgb16ToLinear16Lut() {
    static const std::vector<uint16_t> lut = [] {
        std::vector<uint16_t> t(65536);
        for (int i = 0; i < 65536; ++i) {
            const float l = srgbToLinear(float(i) / 65535.0f);
            t[i] = uint16_t(std::clamp(l, 0.0f, 1.0f) * 65535.0f + 0.5f);
        }
        return t;
    }();
    return lut;
}

cudaChannelFormatDesc channelDesc(int channels, int bits) {
    const cudaChannelFormatKind kind = bits == 32 ? cudaChannelFormatKindFloat : cudaChannelFormatKindUnsigned;
    return cudaCreateChannelDesc(bits, channels >= 2 ? bits : 0, channels >= 4 ? bits : 0, channels >= 4 ? bits : 0, kind);
}

void uploadToArray(GpuImage& img, const void* pixels, bool envMap) {
    const size_t pixelBytes = size_t(img.gpuChannels) * (img.bitsPerChannel / 8);
    const cudaChannelFormatDesc desc = channelDesc(img.gpuChannels, img.bitsPerChannel);
    CUDA_CHECK(cudaMallocArray(&img.array, &desc, size_t(img.width), size_t(img.height)));
    CUDA_CHECK(cudaMemcpy2DToArray(img.array, 0, 0, pixels, size_t(img.width) * pixelBytes,
                                   size_t(img.width) * pixelBytes, size_t(img.height), cudaMemcpyHostToDevice));

    cudaResourceDesc rd{};
    rd.resType         = cudaResourceTypeArray;
    rd.res.array.array = img.array;

    cudaTextureDesc td{};
    td.addressMode[0]   = cudaAddressModeWrap;
    td.addressMode[1]   = envMap ? cudaAddressModeClamp : cudaAddressModeWrap;
    td.filterMode       = cudaFilterModeLinear;
    td.readMode         = img.bitsPerChannel == 32 ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    td.sRGB             = (img.srgb && img.bitsPerChannel == 8) ? 1 : 0;
    CUDA_CHECK(cudaCreateTextureObject(&img.tex, &rd, &td, nullptr));
    img.gpuBytes = pixelBytes * size_t(img.width) * size_t(img.height);
}

// Box-filtered RGBA8 preview for the GL rasterizer.
template <typename T>
void buildPreview(GpuImage& img, const T* src, int previewMax) {
    const int maxDim = std::max(img.width, img.height);
    const int f  = std::max(1, (maxDim + previewMax - 1) / previewMax);
    const int pw = std::max(1, img.width / f), ph = std::max(1, img.height / f);
    img.previewWidth  = pw;
    img.previewHeight = ph;
    img.preview.resize(size_t(pw) * ph * 4);
    const int   nc    = img.gpuChannels;
    const float scale = sizeof(T) == 1 ? 1.0f : 1.0f / 257.0f;
    for (int y = 0; y < ph; ++y) {
        for (int x = 0; x < pw; ++x) {
            float acc[4] = {0, 0, 0, 0};
            int   cnt    = 0;
            for (int sy = 0; sy < f; ++sy) {
                const int yy = std::min(y * f + sy, img.height - 1);
                for (int sx = 0; sx < f; ++sx) {
                    const int xx = std::min(x * f + sx, img.width - 1);
                    const T*  p  = src + (size_t(yy) * img.width + xx) * nc;
                    for (int c = 0; c < nc; ++c) acc[c] += float(p[c]);
                    ++cnt;
                }
            }
            uint8_t* d = &img.preview[(size_t(y) * pw + x) * 4];
            const float inv = scale / float(cnt);
            if (nc == 1) {
                const uint8_t g = uint8_t(std::clamp(acc[0] * inv, 0.0f, 255.0f));
                d[0] = d[1] = d[2] = g;
                d[3] = 255;
            } else if (nc == 2) {
                const uint8_t g = uint8_t(std::clamp(acc[0] * inv, 0.0f, 255.0f));
                d[0] = d[1] = d[2] = g;
                d[3] = uint8_t(std::clamp(acc[1] * inv, 0.0f, 255.0f));
            } else {
                for (int c = 0; c < 4; ++c) d[c] = uint8_t(std::clamp(acc[c] * inv, 0.0f, 255.0f));
            }
        }
    }
}

// Expand packed N-channel pixels (already in a 4-channel-stride buffer) so the
// buffer holds the GPU layout.  For 3 channels: fill alpha. For grey colour: replicate.
template <typename T>
void finalizeChannels(T* buf, size_t pixelCount, int srcCh, int dstCh, T one) {
    if (dstCh == 4 && srcCh == 3) {
        for (size_t i = 0; i < pixelCount; ++i) buf[i * 4 + 3] = one;
    } else if (dstCh == 4 && srcCh == 1) {
        for (size_t i = 0; i < pixelCount; ++i) {
            T* p = buf + i * 4;
            p[1] = p[2] = p[0];
            p[3] = one;
        }
    } else if (dstCh == 4 && srcCh == 2) {
        for (size_t i = 0; i < pixelCount; ++i) {
            T* p = buf + i * 4;
            p[3] = p[1];
            p[1] = p[2] = p[0];
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
std::unique_ptr<GpuImage> loadTextureImage(const std::string& path, bool srgb, int previewMaxSize,
                                           PinnedStaging& staging, int& sourceChannels, std::string& err) {
    auto in = OIIO::ImageInput::open(path);
    if (!in) {
        err = "OpenImageIO: cannot open '" + path + "': " + OIIO::geterror();
        return nullptr;
    }
    const OIIO::ImageSpec& spec = in->spec();
    const int W = spec.width, H = spec.height;
    const int srcCh = std::clamp(spec.nchannels, 1, 4);
    sourceChannels  = srcCh;
    if (W <= 0 || H <= 0) {
        err = "OpenImageIO: invalid image size in '" + path + "'";
        return nullptr;
    }

    const bool is8bit = spec.format.basetype == OIIO::TypeDesc::UINT8 || spec.format.basetype == OIIO::TypeDesc::INT8;
    const int  bits   = is8bit ? 8 : 16;
    int dstCh;
    if (srgb) dstCh = 4;                    // colour: always RGBA (hardware sRGB decode on uchar4)
    else dstCh = srcCh >= 3 ? 4 : srcCh;    // data: 1, 2 or 4 channels

    const size_t bpc        = size_t(bits / 8);
    const size_t pixelCount = size_t(W) * size_t(H);
    void* buf = staging.get(pixelCount * dstCh * bpc);
    const OIIO::TypeDesc fmt = bits == 8 ? OIIO::TypeDesc::UINT8 : OIIO::TypeDesc::UINT16;
    const OIIO::stride_t xstride = OIIO::stride_t(dstCh * bpc);
    if (!in->read_image(0, 0, 0, srcCh, fmt, buf, xstride)) {
        err = "OpenImageIO: failed to read '" + path + "': " + in->geterror();
        return nullptr;
    }
    in->close();

    auto img = std::make_unique<GpuImage>();
    img->path           = path;
    img->width          = W;
    img->height         = H;
    img->gpuChannels    = dstCh;
    img->bitsPerChannel = bits;
    img->srgb           = srgb;

    if (bits == 8) {
        auto* p = static_cast<uint8_t*>(buf);
        finalizeChannels<uint8_t>(p, pixelCount, srcCh, dstCh, 255);
        buildPreview<uint8_t>(*img, p, previewMaxSize);
    } else {
        auto* p = static_cast<uint16_t*>(buf);
        finalizeChannels<uint16_t>(p, pixelCount, srcCh, dstCh, 65535);
        buildPreview<uint16_t>(*img, p, previewMaxSize);
        if (srgb) {
            // Hardware sRGB decode is 8-bit only: linearise 16-bit colour on the CPU.
            const auto& lut = srgb16ToLinear16Lut();
            for (size_t i = 0; i < pixelCount; ++i)
                for (int c = 0; c < 3; ++c) p[i * 4 + c] = lut[p[i * 4 + c]];
        }
    }
    uploadToArray(*img, buf, false);
    return img;
}

std::unique_ptr<GpuImage> loadEnvironmentImage(const std::string& path, PinnedStaging& staging,
                                               const float** hostPixels, std::string& err) {
    auto in = OIIO::ImageInput::open(path);
    if (!in) {
        err = "OpenImageIO: cannot open '" + path + "': " + OIIO::geterror();
        return nullptr;
    }
    const OIIO::ImageSpec& spec = in->spec();
    const int W = spec.width, H = spec.height;
    const int srcCh = std::clamp(spec.nchannels, 1, 4);
    const size_t pixelCount = size_t(W) * size_t(H);
    auto* buf = static_cast<float*>(staging.get(pixelCount * 4 * sizeof(float)));
    if (!in->read_image(0, 0, 0, std::min(srcCh, 3), OIIO::TypeDesc::FLOAT, buf, OIIO::stride_t(4 * sizeof(float)))) {
        err = "OpenImageIO: failed to read '" + path + "': " + in->geterror();
        return nullptr;
    }
    in->close();
    for (size_t i = 0; i < pixelCount; ++i) {
        float* p = buf + i * 4;
        if (srcCh < 3) p[1] = p[2] = p[0];
        for (int c = 0; c < 3; ++c)
            if (!std::isfinite(p[c]) || p[c] < 0.0f) p[c] = 0.0f;
        p[3] = 1.0f;
    }
    auto img = createFloatImage(buf, W, H, path);
    if (hostPixels) *hostPixels = buf;
    return img;
}

std::unique_ptr<GpuImage> createFloatImage(const float* rgba, int width, int height, const std::string& name) {
    auto img = std::make_unique<GpuImage>();
    img->path           = name;
    img->width          = width;
    img->height         = height;
    img->gpuChannels    = 4;
    img->bitsPerChannel = 32;
    img->srgb           = false;
    uploadToArray(*img, rgba, true);
    return img;
}

bool writeImageRGBA8(const std::string& path, const uint8_t* rgba, int width, int height, bool flipY,
                     std::string& err) {
    auto out = OIIO::ImageOutput::create(path);
    if (!out) {
        err = "OpenImageIO: cannot create '" + path + "': " + OIIO::geterror();
        return false;
    }
    OIIO::ImageSpec spec(width, height, 4, OIIO::TypeDesc::UINT8);
    if (!out->open(path, spec)) {
        err = "OpenImageIO: cannot open '" + path + "' for writing: " + out->geterror();
        return false;
    }
    const OIIO::stride_t row = OIIO::stride_t(width) * 4;
    const uint8_t* start = flipY ? rgba + size_t(height - 1) * row : rgba;
    const bool ok = out->write_image(OIIO::TypeDesc::UINT8, start, OIIO::AutoStride, flipY ? -row : row);
    if (!ok) err = out->geterror();
    out->close();
    return ok;
}

}  // namespace gpt
