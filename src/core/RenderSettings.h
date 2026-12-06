#pragma once
// User-tunable settings shared by the HUD, main loop and both renderers.
#include <cstdint>

namespace gpt {

enum class RenderMode : int {
    Raster      = 0,  // OpenGL 4.6 PBR-lite rasterizer (default)
    Progressive = 1,  // progressive path tracing, denoised every frame; restarts when the camera moves [T toggles]
};

enum class ToneMapper : int { ACES = 0, AgX = 1, Linear = 2 };

struct RenderSettings {
    RenderMode mode = RenderMode::Raster;

    // --- Path tracing -------------------------------------------------------
    int   maxSpp          = 1024;   // 16 .. 16384
    int   maxBounces      = 8;      // 2 .. 16
    float fireflyClamp    = 10.0f;  // max luminance of an indirect contribution (0 = off)
    bool  denoiserEnabled = true;

    // --- Camera movement that restarts the accumulation ---------------------
    float resetPosEpsilon = 0.001f;  // scene units
    float resetRotEpsilon = 0.05f;   // degrees

    // --- Display ------------------------------------------------------------
    float      exposureEV = 3.0f;   // -10 .. +10 (the applied exposure; driven by the meter in auto mode)
    ToneMapper toneMapper = ToneMapper::AgX;
    bool       autoExposure     = true;   // meter the view and adapt exposureEV
    float      exposureCompEV   = 0.0f;   // auto mode: offset from mid-grey, -5 .. +5
    float      exposureAdaptSec = 0.25f;  // auto mode: adaptation time constant, 0.05 .. 1 s (x2 towards dark)

    // --- Environment --------------------------------------------------------
    float envIntensityScale = 1.0f;
    float envRotationDeg    = 0.0f;  // extra yaw applied on top of the USD dome transform
    bool  envVisibleToCamera = true;

    // --- Raster -------------------------------------------------------------
    bool  rasterShadows    = true;
    float rasterSunScale   = 1.0f;
    float rasterAmbient    = 1.0f;

    // --- Navigation ---------------------------------------------------------
    float moveSpeed        = 2.4f;   // scene units / s (scaled by scroll multiplier); set at load from metersPerUnit
    float speedMultiplier  = 1.0f;
    float mouseSensitivity = 0.0022f;
    float keyLookSpeedDeg  = 90.0f;  // arrow-key pan / tilt rate in deg/s (x2 with Shift)
    bool  vsync            = true;
};

}  // namespace gpt
