#pragma once
// Floating Dear ImGui + ImPlot HUD: render settings and live telemetry.
#include "core/LoadProgress.h"
#include "core/RenderSettings.h"

#include <SDL3/SDL.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gpt {

struct HudStats {
    RenderMode  mode            = RenderMode::Raster;
    uint32_t    spp             = 0;
    bool        converged       = false;
    bool        denoisedShown   = false;
    uint32_t    denoisedSpp     = 0;
    float       denoiseMs       = 0.0f;
    float       frameMs         = 0.0f;
    float       batchMs         = 0.0f;
    double      mraysPerSec     = 0.0;
    int         renderWidth     = 0;
    int         renderHeight    = 0;
    size_t      vramFree        = 0;
    size_t      vramTotal       = 0;
    size_t      processVram     = 0;  // what this app allocated (approx.)
    std::string gpuName;
    std::string denoiserModel;
    bool        denoiserTiled   = false;
    uint32_t    denoiserTile    = 0;
    size_t      blasBytes = 0, tlasBytes = 0, textureBytes = 0, frameBytes = 0, denoiserBytes = 0;
    size_t      uniqueMeshes = 0, instances = 0, uniqueTris = 0, instancedTris = 0, emissiveTris = 0;
    int         rasterDrawCalls = 0;
    bool        mouseCaptured   = false;
    std::string scenePath;
    const std::vector<std::string>* cameraNames = nullptr;  // USD cameras
    int         cameraIndex     = -1;                     // last selected USD camera
};

struct HudActions {
    bool       modeChanged     = false;
    RenderMode newMode         = RenderMode::Raster;
    bool       denoiseNow      = false;
    bool       resetAccum      = false;  // trace-affecting setting changed
    bool       lightingChanged = false;  // env rotation / intensity
    bool       screenshot      = false;
    bool       vsyncChanged    = false;
    int        cameraSelected  = -1;     // USD camera picked in the HUD
};

class HudOverlay {
public:
    bool initialize(SDL_Window* window, SDL_GLContext context);
    void shutdown();

    bool processEvent(const SDL_Event& e);  // returns true if ImGui consumed it
    bool wantsMouse() const;
    bool wantsKeyboard() const;
    bool wantsTextInput() const;  // a HUD text field is being edited

    void       beginFrame();
    HudActions draw(RenderSettings& s, const HudStats& stats);
    void       render();

    // Startup screen while a scene loads: file name, overall progress bar, current stage
    // and what it is working on.  Call between beginFrame() and render().
    void drawLoadingScreen(const std::string& fileName, const LoadProgress::Snapshot& p);

    // Telemetry history (time in seconds).
    void pushSample(double timeSec, double mraysPerSec, double frameMs);

    bool visible = true;

private:
    static constexpr int kHistory = 600;
    std::array<float, kHistory> t_{}, mrays_{}, ms_{};
    int  head_   = 0;
    int  count_  = 0;
    bool initialized_ = false;
};

}  // namespace gpt
