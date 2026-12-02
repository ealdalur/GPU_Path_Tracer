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
#include "scene/Scene.h"

#include <string>

namespace gpt {

// How glass-named (glass/crystal) materials are rendered.
enum class GlassMode {
    Auto,   // per mesh: flat sheets thin, objects with volume solid (refracting)
    Thin,   // always thin-walled (straight-through)
    Solid,  // always solid (refracting)
};

struct UsdLoadOptions {
    std::string envOverride;          // replace/define the dome light texture
    int         previewMaxSize = 1024;// upper bound for GL navigation-renderer textures
    bool        glassByName    = true;// detect glass from material names (window/glass/crystal ...)
    GlassMode   glassMode      = GlassMode::Auto;
    bool        verbose        = true;

    // VRAM texture budget.  By default the path-tracer textures get kTextureVramShare of the
    // GPU's total VRAM and the GL previews kPreviewVramShare; the largest power-of-two
    // resolution cap that fits is chosen, so 8 GB GPUs downscale more than 16 GB ones.
    size_t textureBudgetMB = 0;       // 0 = automatic; otherwise explicit path-tracer texture budget
    int    maxTextureSize  = 0;       // 0 = automatic; otherwise force this max resolution (px)

    static constexpr double kTextureVramShare = 0.45;
    static constexpr double kPreviewVramShare = 0.06;
};

bool loadUsdScene(const std::string& path, const UsdLoadOptions& options, Scene& scene, std::string& err);

// Loads options.envOverride (or a procedural sky if empty) when the stage has no dome light.
bool setupEnvironment(Scene& scene, const std::string& envPath, std::string& err);

}  // namespace gpt
