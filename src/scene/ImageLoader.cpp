#include "scene/ImageLoader.h"

#include "core/CudaCheck.h"

#include <OpenImageIO/imageio.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>
#include <new>

namespace gpt {

// ---------------------------------------------------------------------------
PinnedStaging::~PinnedStaging() { release(); }

void PinnedStaging::release() {
    if (!ptr_) return;
    if (pinned_) cudaFreeHost(ptr_);
    else std::free(ptr_);
    ptr_      = nullptr;
    capacity_ = 0;
}

void* PinnedStaging::get(size_t bytes) {
    if (bytes > capacity_) {
        const size_t newCap = std::max(bytes, capacity_ + capacity_ / 2);
        release();
        if (pinned_) {
            CUDA_CHECK(cudaMallocHost(&ptr_, newCap));
        } else {
            ptr_ = std::malloc(newCap);
            if (!ptr_) throw std::bad_alloc();
        }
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

// 8-bit sRGB <-> linear lookup tables for gamma-correct downsampling.
const float* srgb8ToLinearLut() {
    static const std::vector<float> lut = [] {
        std::vector<float> t(256);
        for (int i = 0; i < 256; ++i) t[i] = srgbToLinear(float(i) / 255.0f);
        return t;
    }();
    return lut.data();
}
uint8_t linearToSrgb8(float l) {
    static const std::vector<uint8_t> lut = [] {
        std::vector<uint8_t> t(4096);
        for (int i = 0; i < 4096; ++i) {
            const float x = float(i) / 4095.0f;
            const float s = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
            t[i] = uint8_t(std::clamp(s, 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        return t;
    }();
    return lut[size_t(std::clamp(l, 0.0f, 1.0f) * 4095.0f + 0.5f)];
}

// In-place 2x2 box downsample (each output pixel only reads source pixels at or after
// its own offset, so the buffer can be reused).  8-bit sRGB colour channels are
// averaged in linear light; alpha and data channels are averaged directly.
template <typename T>
void halveInPlace(T* p, int& W, int& H, int ch, bool srgbColor) {
    const int W2 = std::max(1, W / 2), H2 = std::max(1, H / 2);
    const float* dec = srgb8ToLinearLut();
    for (int y = 0; y < H2; ++y) {
        const int y0 = std::min(2 * y, H - 1), y1 = std::min(2 * y + 1, H - 1);
        for (int x = 0; x < W2; ++x) {
            const int x0 = std::min(2 * x, W - 1), x1 = std::min(2 * x + 1, W - 1);
            const T* a = p + (size_t(y0) * W + x0) * ch;
            const T* b = p + (size_t(y0) * W + x1) * ch;
            const T* c = p + (size_t(y1) * W + x0) * ch;
            const T* d = p + (size_t(y1) * W + x1) * ch;
            T* o = p + (size_t(y) * W2 + x) * ch;
            for (int k = 0; k < ch; ++k) {
                if constexpr (std::is_floating_point_v<T>) {
                    o[k] = 0.25f * (a[k] + b[k] + c[k] + d[k]);
                    continue;
                } else if constexpr (sizeof(T) == 1) {
                    if (srgbColor && k < 3) {
                        o[k] = linearToSrgb8(0.25f * (dec[a[k]] + dec[b[k]] + dec[c[k]] + dec[d[k]]));
                        continue;
                    }
                }
                if constexpr (!std::is_floating_point_v<T>) o[k] = T((uint32_t(a[k]) + b[k] + c[k] + d[k] + 2u) / 4u);
            }
        }
    }
    W = W2;
    H = H2;
}

cudaChannelFormatDesc channelDesc(int channels, int bits, bool isFloat) {
    const cudaChannelFormatKind kind = (bits == 32 || isFloat) ? cudaChannelFormatKindFloat : cudaChannelFormatKindUnsigned;
    return cudaCreateChannelDesc(bits, channels >= 2 ? bits : 0, channels >= 4 ? bits : 0, channels >= 4 ? bits : 0, kind);
}

void uploadToArray(GpuImage& img, const void* pixels, bool envMap) {
    const size_t pixelBytes = size_t(img.gpuChannels) * (img.bitsPerChannel / 8);
    const cudaChannelFormatDesc desc = channelDesc(img.gpuChannels, img.bitsPerChannel, img.floatData);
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
    td.readMode         = (img.bitsPerChannel == 32 || img.floatData) ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    td.sRGB             = (img.srgb && img.bitsPerChannel == 8) ? 1 : 0;
    CUDA_CHECK(cudaCreateTextureObject(&img.tex, &rd, &td, nullptr));
    img.gpuBytes = pixelBytes * size_t(img.width) * size_t(img.height);
}

// Box-filtered RGBA8 preview for the GL rasterizer.
template <typename T>
void buildPreview(GpuImage& img, const T* src, int previewMax) {
    int pw = 0, ph = 0;
    previewSize(img.width, img.height, previewMax, pw, ph);
    const int f = std::max(1, (std::max(img.width, img.height) + previewMax - 1) / previewMax);
    img.previewWidth  = pw;
    img.previewHeight = ph;
    img.preview.resize(size_t(pw) * ph * 4);
    const int   nc    = img.gpuChannels;
    const float scale = std::is_floating_point_v<T> ? 255.0f / img.previewScale : (sizeof(T) == 1 ? 1.0f : 1.0f / 257.0f);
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
// Per-channel min / max / mean (normalised to 0..1) of the texels that go to the GPU.
template <typename T>
void computeChannelStats(GpuImage& img, const T* p) {
    const int    nc = img.gpuChannels;
    const size_t n  = size_t(img.width) * size_t(img.height);
    const double scale = std::is_floating_point_v<T> ? 1.0 : 1.0 / double(std::numeric_limits<T>::max());
    for (int c = 0; c < nc; ++c) {
        T lo = std::numeric_limits<T>::max(), hi = std::numeric_limits<T>::lowest();
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const T v = p[i * nc + c];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
            sum += v;
        }
        img.channelMin[c]  = float(lo * scale);
        img.channelMax[c]  = float(hi * scale);
        img.channelMean[c] = float(sum / double(std::max<size_t>(n, 1)) * scale);
    }
    for (int c = nc; c < 4; ++c) {  // channels the texture unit fills in: 0 for g/b, 1 for alpha
        const float v = (c == 3) ? 1.0f : 0.0f;
        img.channelMin[c] = img.channelMax[c] = img.channelMean[c] = v;
    }
}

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

// IEEE half from float, round to nearest even (F. Giesen's float_to_half_fast3_rtne).
// Callers clamp to the finite half range first.
uint16_t floatToHalf(float value) {
    uint32_t f;
    std::memcpy(&f, &value, 4);
    const uint32_t sign = f & 0x80000000u;
    f ^= sign;
    uint16_t o;
    if (f >= (127u + 16u) << 23) {
        o = f > (255u << 23) ? 0x7e00 : 0x7c00;  // NaN / Inf
    } else if (f < (113u << 23)) {  // subnormal half (or zero)
        const uint32_t magicU = ((127u - 15u) + (23u - 10u) + 1u) << 23;
        float magic, v;
        std::memcpy(&magic, &magicU, 4);
        std::memcpy(&v, &f, 4);
        v += magic;
        std::memcpy(&f, &v, 4);
        o = uint16_t(f - magicU);
    } else {
        const uint32_t mantOdd = (f >> 13) & 1u;
        f += (uint32_t(15 - 127) << 23) + 0xfffu;
        f += mantOdd;
        o = uint16_t(f >> 13);
    }
    return uint16_t(o | (sign >> 16));
}

bool isFloatFormat(const OIIO::TypeDesc& t) {
    return t.basetype == OIIO::TypeDesc::HALF || t.basetype == OIIO::TypeDesc::FLOAT || t.basetype == OIIO::TypeDesc::DOUBLE;
}

}  // namespace

// ---------------------------------------------------------------------------
void textureGpuLayout(int srcChannels, bool is8bit, bool srgb, int& gpuChannels, int& bitsPerChannel) {
    bitsPerChannel = is8bit ? 8 : 16;
    if (srgb) gpuChannels = 4;                              // colour: always RGBA (hardware sRGB decode on uchar4)
    else gpuChannels = srcChannels >= 3 ? 4 : srcChannels;  // data: 1, 2 or 4 channels
}

void downscaledSize(int width, int height, int maxDimension, int& outWidth, int& outHeight) {
    outWidth  = width;
    outHeight = height;
    if (maxDimension <= 0) return;
    while (std::max(outWidth, outHeight) > maxDimension && (outWidth > 1 || outHeight > 1)) {
        outWidth  = std::max(1, outWidth / 2);
        outHeight = std::max(1, outHeight / 2);
    }
}

void previewSize(int width, int height, int previewMax, int& outWidth, int& outHeight) {
    const int f = std::max(1, (std::max(width, height) + previewMax - 1) / previewMax);
    outWidth  = std::max(1, width / f);
    outHeight = std::max(1, height / f);
}

// Material textures are read with straight (unassociated) alpha: UsdUVTexture returns the
// file's channel values as stored, so an RGBA texture's colour must not be premultiplied
// by its alpha.  (OpenImageIO associates alpha by default, which turned the tint of
// constant-alpha glass textures - rgb 0.9, alpha 0.04 - almost black.)
static std::unique_ptr<OIIO::ImageInput> openTexture(const std::string& path) {
    OIIO::ImageSpec config;
    config.attribute("oiio:UnassociatedAlpha", 1);
    return OIIO::ImageInput::open(path, &config);
}

bool queryTextureInfo(const std::string& path, bool srgb, TextureInfo& info, std::string& err) {
    auto in = openTexture(path);
    if (!in) {
        err = "OpenImageIO: cannot open '" + path + "': " + OIIO::geterror();
        return false;
    }
    const OIIO::ImageSpec& spec = in->spec();
    info.width  = spec.width;
    info.height = spec.height;
    const bool is8bit = spec.format.basetype == OIIO::TypeDesc::UINT8 || spec.format.basetype == OIIO::TypeDesc::INT8;
    textureGpuLayout(std::clamp(spec.nchannels, 1, 4), is8bit, srgb && !isFloatFormat(spec.format), info.gpuChannels,
                     info.bitsPerChannel);
    in->close();
    return info.width > 0 && info.height > 0;
}

// Half / float source (e.g. an EXR emission or displacement map): kept as half-float on
// the GPU so values above 1 survive (a [0, 1] integer texture would clip them).  Float
// images are linear, as USD's 'auto' colour space treats them.  The GL preview stores
// value / previewScale in 8 bits.
static std::unique_ptr<GpuImage> loadHdrTexture(std::unique_ptr<OIIO::ImageInput> in, const std::string& path,
                                                int maxDimension, int previewMaxSize, PinnedStaging& staging,
                                                std::string& err) {
    const OIIO::ImageSpec& spec = in->spec();
    const int W = spec.width, H = spec.height;
    const int srcCh = std::clamp(spec.nchannels, 1, 4);
    int dstCh = 4, bits = 16;
    textureGpuLayout(srcCh, false, false, dstCh, bits);
    const size_t pixelCount = size_t(W) * size_t(H);
    auto* p = static_cast<float*>(staging.get(pixelCount * dstCh * sizeof(float)));
    if (!in->read_image(0, 0, 0, srcCh, OIIO::TypeDesc::FLOAT, p, OIIO::stride_t(dstCh * sizeof(float)))) {
        err = "OpenImageIO: failed to read '" + path + "': " + in->geterror();
        return nullptr;
    }
    in->close();
    for (size_t i = 0; i < pixelCount * dstCh; ++i)
        p[i] = std::isfinite(p[i]) ? std::clamp(p[i], -65504.0f, 65504.0f) : 0.0f;

    auto img = std::make_unique<GpuImage>();
    img->path           = path;
    img->sourceWidth    = W;
    img->sourceHeight   = H;
    img->gpuChannels    = dstCh;
    img->bitsPerChannel = bits;
    img->srgb           = false;
    img->floatData      = true;
    finalizeChannels<float>(p, pixelCount, srcCh, dstCh, 1.0f);
    int w = W, h = H;
    while (maxDimension > 0 && std::max(w, h) > maxDimension && (w > 1 || h > 1)) halveInPlace(p, w, h, dstCh, false);
    img->width  = w;
    img->height = h;
    float peak = 1.0f;
    for (size_t i = 0; i < size_t(w) * h * dstCh; ++i) peak = std::max(peak, p[i]);
    img->previewScale = peak;
    buildPreview<float>(*img, p, previewMaxSize);
    computeChannelStats<float>(*img, p);
    std::vector<uint16_t> half(size_t(w) * h * dstCh);
    for (size_t i = 0; i < half.size(); ++i) half[i] = floatToHalf(p[i]);
    uploadToArray(*img, half.data(), false);
    return img;
}

std::unique_ptr<GpuImage> loadTextureImage(const std::string& path, bool srgb, int maxDimension, int previewMaxSize,
                                           PinnedStaging& staging, int& sourceChannels, std::string& err) {
    auto in = openTexture(path);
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
    if (isFloatFormat(spec.format)) return loadHdrTexture(std::move(in), path, maxDimension, previewMaxSize, staging, err);
    int dstCh = 4, bits = 8;
    textureGpuLayout(srcCh, is8bit, srgb, dstCh, bits);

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
    img->sourceWidth    = W;
    img->sourceHeight   = H;
    img->gpuChannels    = dstCh;
    img->bitsPerChannel = bits;
    img->srgb           = srgb;

    // Downscale to the VRAM-budget cap (2x2 box steps), then build the GL preview.
    int w = W, h = H;
    if (bits == 8) {
        auto* p = static_cast<uint8_t*>(buf);
        finalizeChannels<uint8_t>(p, pixelCount, srcCh, dstCh, 255);
        while (maxDimension > 0 && std::max(w, h) > maxDimension && (w > 1 || h > 1)) halveInPlace(p, w, h, dstCh, srgb);
        img->width  = w;
        img->height = h;
        buildPreview<uint8_t>(*img, p, previewMaxSize);
        computeChannelStats<uint8_t>(*img, p);
    } else {
        auto* p = static_cast<uint16_t*>(buf);
        finalizeChannels<uint16_t>(p, pixelCount, srcCh, dstCh, 65535);
        // 16-bit colour is averaged in its encoded space (rare in practice).
        while (maxDimension > 0 && std::max(w, h) > maxDimension && (w > 1 || h > 1)) halveInPlace(p, w, h, dstCh, false);
        img->width  = w;
        img->height = h;
        buildPreview<uint16_t>(*img, p, previewMaxSize);
        computeChannelStats<uint16_t>(*img, p);  // before the RGB linearisation below (alpha is unaffected)
        if (srgb) {
            // Hardware sRGB decode is 8-bit only: linearise 16-bit colour on the CPU.
            const auto& lut = srgb16ToLinear16Lut();
            const size_t n = size_t(w) * size_t(h);
            for (size_t i = 0; i < n; ++i)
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
