#pragma once
// ============================================================================
//  OpenUSD (.usdc / .usda / .usdz) ingestion via TinyUSDZ + Tydra.
//   - composition (sublayers / references / payloads / inherits / variants)
//   - triangle meshes with GeomSubset material binding
//   - instancing: identical mesh content (USD instanceable prototypes, Blender
//     linked duplicates, PointInstancer prototypes) is de-duplicated so each
//     unique mesh becomes ONE compacted BLAS, placed many times in the TLAS
//   - UsdPreviewSurface materials + UsdUVTexture images (OpenImageIO -> CUDA)
//   - UsdLuxDomeLight (equirect .exr, intensity, exposure, transform) with a
//     GPU-built 2D importance-sampling CDF, UsdLuxDistantLight, emissive meshes
// ============================================================================
#include "core/LoadProgress.h"
#include "scene/Scene.h"

#include <string>

namespace gpt {

// How transmissive materials (constant opacity < 1) are rendered.
enum class TransmissionMode {
    Auto,   // per connected piece: open or flat => thin, closed with volume => solid (refracting)
    Thin,   // always thin-walled (light passes through the sheet)
    Solid,  // always solid (refracting)
};

struct UsdLoadOptions {
    std::string      envOverride;                       // replace/define the dome light texture
    int              previewMaxSize   = 1024;           // upper bound for GL navigation-renderer textures
    TransmissionMode transmissionMode = TransmissionMode::Auto;
    bool        verbose        = true;

    // VRAM texture budget.  By default the path-tracer textures get kTextureVramShare of the
    // GPU's total VRAM and the GL previews kPreviewVramShare; the largest power-of-two
    // resolution cap that fits is chosen, so 8 GB GPUs downscale more than 16 GB ones.
    size_t textureBudgetMB = 0;       // 0 = automatic; otherwise explicit path-tracer texture budget
    int    maxTextureSize  = 0;       // 0 = automatic; otherwise force this max resolution (px)

    // Optional progress reporting (the load may run on a worker thread): the loader's
    // stages fill [progressBegin, progressEnd] of the bar.
    LoadProgress* progress      = nullptr;
    float         progressBegin = 0.0f;
    float         progressEnd   = 1.0f;

    static constexpr double kTextureVramShare = 0.45;
    static constexpr double kPreviewVramShare = 0.06;
};

bool loadUsdScene(const std::string& path, const UsdLoadOptions& options, Scene& scene, std::string& err);

// Loads options.envOverride (or a procedural sky if empty) when the stage has no dome light.
bool setupEnvironment(Scene& scene, const std::string& envPath, std::string& err);

}  // namespace gpt
