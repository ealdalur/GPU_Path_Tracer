// ============================================================================
//  GPU Path Tracer - application entry point
//
//   Mode 1  OpenGL 4.6 rasterizer (default)        - fly-through navigation
//   Mode 2  Progressive OptiX path tracer   [T]    - frozen camera, batched spp,
//                                                    periodic AI denoising,
//                                                    auto-abort on navigation
//   Mode 3  Live OptiX path tracer          [L]    - 1-4 spp/frame + per-frame
//                                                    denoise, accumulates when idle
// ============================================================================

// ---- Hybrid-graphics override: force the NVIDIA dGPU for the GL context -----
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement                  = 0x00000001;
__declspec(dllexport) int           AmdPowerXpressRequestHighPerformance = 1;
}

#define SDL_MAIN_HANDLED
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <glad/glad.h>  // before cuda_gl_interop.h
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include "core/AutoExposure.h"
#include "core/Camera.h"
#include "core/CudaCheck.h"
#include "core/RenderSettings.h"
#include "render/GlRasterizer.h"
#include "render/OptixRenderer.h"
#include "scene/ImageLoader.h"
#include "scene/UsdLoader.h"
#include "ui/HudOverlay.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace gpt;

namespace {

// ---------------------------------------------------------------------------
//  Command line
// ---------------------------------------------------------------------------
struct CliOptions {
    std::string scenePath;
    std::string envPath;
    std::string screenshotPath;
    int         width  = 1600;
    int         height = 900;
    RenderMode  mode   = RenderMode::Raster;
    int         maxSpp = -1;
    int         batchSpp = -1;
    int         bounces = -1;
    float       exposure = 1e9f;
    bool        noAutoExposure = false;
    bool        exitAfterScreenshot = false;
    bool        noVsync = false;
    TransmissionMode transmissionMode = TransmissionMode::Auto;
    bool        hideHud = false;
    int         textureBudgetMB = 0;
    int         maxTextureSize = 0;
    float       envRotation = 0.0f;
    bool        noDenoise = false;
    int         toneMapper = -1;    // --tonemap: -1 = default
    std::string usdCamera;          // --usd-camera: name (or index) of a USD camera
    bool        hasCamera = false;  // --camera: eye + target in stage coordinates
    float       camera[6] = {};
};

void printUsage() {
    std::printf(
        "Usage: GPU_Path_Tracer.exe <scene.usdc|.usda|.usdz> [options]\n"
        "  --env <file.exr>       override / provide the dome light HDR\n"
        "  --env-rotation <deg>   extra yaw for the dome light\n"
        "  --size <W>x<H>         initial window size (default 1600x900)\n"
        "  --mode raster|pt|live  start mode (default raster)\n"
        "  --spp <n>              max samples per pixel (default 1024)\n"
        "  --batch <n>            batch spp (default 64)\n"
        "  --bounces <n>          max bounce depth (default 8)\n"
        "  --exposure <ev>        fixed exposure in EV stops (turns auto exposure off)\n"
        "  --no-auto-exposure     start with auto exposure off (exposure +3, or the camera's ev_exposure)\n"
        "  --screenshot <file>    save a PNG when converged (pt/live) or after a few frames (raster)\n"
        "  --exit                 quit after --screenshot\n"
        "  --usd-camera <name|n>  start from this USD camera (prim name, or index from the load summary)\n"
        "                         (its userProperties:ev_exposure applies when auto exposure is off)\n"
        "  --camera ex,ey,ez,tx,ty,tz  start camera: eye and look-at target in the stage's own\n"
        "                         coordinates (as authored, e.g. Z-up for Blender exports)\n"
        "  --no-vsync             disable vsync\n"
        "  --no-denoise           start with the denoiser off (raw path-traced output)\n"
        "  --tonemap agx|aces|linear  tone mapper (default agx)\n"
        "  --transmission auto|thin|solid  transmissive pieces: by geometry (default), always thin, always solid\n"
        "  --hide-hud             start with the HUD hidden\n"
        "  --texture-budget-mb <n> path-tracer texture VRAM budget (default: 45%% of the GPU's VRAM)\n"
        "  --max-texture-size <n> force the max texture resolution in px (default: chosen from the budget)\n");
}

bool parseCli(int argc, char** argv, CliOptions& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { printUsage(); std::exit(0); }
        else if (a == "--env") o.envPath = next("--env");
        else if (a == "--env-rotation") o.envRotation = float(std::atof(next("--env-rotation")));
        else if (a == "--size") {
            const char* v = next("--size");
            if (std::sscanf(v, "%dx%d", &o.width, &o.height) != 2) { std::fprintf(stderr, "bad --size\n"); return false; }
        } else if (a == "--mode") {
            const std::string m = next("--mode");
            o.mode = m == "pt" || m == "progressive" ? RenderMode::Progressive : (m == "live" ? RenderMode::Live : RenderMode::Raster);
        } else if (a == "--spp") o.maxSpp = std::atoi(next("--spp"));
        else if (a == "--batch") o.batchSpp = std::atoi(next("--batch"));
        else if (a == "--bounces") o.bounces = std::atoi(next("--bounces"));
        else if (a == "--exposure") o.exposure = float(std::atof(next("--exposure")));
        else if (a == "--screenshot") o.screenshotPath = next("--screenshot");
        else if (a == "--exit") o.exitAfterScreenshot = true;
        else if (a == "--no-auto-exposure") o.noAutoExposure = true;
        else if (a == "--no-vsync") o.noVsync = true;
        else if (a == "--no-denoise") o.noDenoise = true;
        else if (a == "--tonemap") {
            const std::string t = next("--tonemap");
            if (t == "aces") o.toneMapper = int(ToneMapper::ACES);
            else if (t == "agx") o.toneMapper = int(ToneMapper::AgX);
            else if (t == "linear") o.toneMapper = int(ToneMapper::Linear);
            else { std::fprintf(stderr, "--tonemap must be aces, agx or linear\n"); return false; }
        }
        else if (a == "--usd-camera") o.usdCamera = next("--usd-camera");
        else if (a == "--camera") {
            const char* v = next("--camera");
            if (std::sscanf(v, "%f,%f,%f,%f,%f,%f", &o.camera[0], &o.camera[1], &o.camera[2], &o.camera[3],
                            &o.camera[4], &o.camera[5]) != 6) {
                std::fprintf(stderr, "--camera expects ex,ey,ez,tx,ty,tz\n");
                return false;
            }
            o.hasCamera = true;
        }
        else if (a == "--transmission") {
            const std::string g = next("--transmission");
            if (g == "auto") o.transmissionMode = TransmissionMode::Auto;
            else if (g == "thin") o.transmissionMode = TransmissionMode::Thin;
            else if (g == "solid") o.transmissionMode = TransmissionMode::Solid;
            else { std::fprintf(stderr, "--transmission must be auto, thin or solid\n"); return false; }
        }
        else if (a == "--hide-hud") o.hideHud = true;
        else if (a == "--texture-budget-mb") o.textureBudgetMB = std::max(0, std::atoi(next("--texture-budget-mb")));
        else if (a == "--max-texture-size") o.maxTextureSize = std::max(0, std::atoi(next("--max-texture-size")));
        else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return false; }
        else o.scenePath = a;
    }
    return !o.scenePath.empty();
}

// ---------------------------------------------------------------------------
//  GPU selection & interop verification
// ---------------------------------------------------------------------------
int selectBlackwellDevice(cudaDeviceProp& chosen) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) throw std::runtime_error("No CUDA devices found.");
    int best = -1, bestSm = -1, fallback = -1, fallbackSm = -1;
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, d));
        std::printf("  CUDA device %d: %s  (sm_%d%d, %d SMs, %.1f GB)\n", d, p.name, p.major, p.minor,
                    p.multiProcessorCount, double(p.totalGlobalMem) / (1 << 30));
        if (p.major >= 10 && p.multiProcessorCount > bestSm) { best = d; bestSm = p.multiProcessorCount; }
        if (p.multiProcessorCount > fallbackSm) { fallback = d; fallbackSm = p.multiProcessorCount; }
    }
    if (best < 0) {
        std::printf("WARNING: no Blackwell (compute capability >= 10.0) GPU found - using device %d.\n", fallback);
        best = fallback;
    }
    CUDA_CHECK(cudaGetDeviceProperties(&chosen, best));
    CUDA_CHECK(cudaSetDevice(best));
    return best;
}

void verifyInteropDevice(int cudaDevice) {
    const char* vendor   = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
    const char* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const char* version  = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    std::printf("OpenGL: %s | %s | %s\n", vendor ? vendor : "?", renderer ? renderer : "?", version ? version : "?");

    unsigned int glDeviceCount = 0;
    int          glDevices[8]  = {};
    const cudaError_t e = cudaGLGetDevices(&glDeviceCount, glDevices, 8, cudaGLDeviceListAll);
    if (e != cudaSuccess || glDeviceCount == 0) {
        cudaGetLastError();
        throw std::runtime_error(
            std::string("The OpenGL context is not running on an NVIDIA GPU (cudaGLGetDevices: ") + cudaGetErrorString(e) +
            ").\nOn Optimus laptops set 'High-performance NVIDIA processor' for GPU_Path_Tracer.exe in the "
            "NVIDIA Control Panel / Windows Graphics Settings.");
    }
    bool same = false;
    for (unsigned i = 0; i < glDeviceCount; ++i) same |= (glDevices[i] == cudaDevice);
    if (!same)
        throw std::runtime_error("OpenGL context and CUDA/OptiX device are different physical GPUs - zero-copy "
                                 "CUDA-GL interop requires the same Blackwell GPU.");
    std::printf("Interop OK: OpenGL context and CUDA device %d are the same physical GPU.\n", cudaDevice);
}

// ---------------------------------------------------------------------------
std::string modeName(RenderMode m) {
    switch (m) {
        case RenderMode::Raster:      return "OpenGL Raster";
        case RenderMode::Progressive: return "Progressive Path Trace";
        case RenderMode::Live:        return "Live Path Trace";
    }
    return "?";
}

void applyUsdCamera(Camera& cam, const SceneCamera& sc, const Scene& scene) {
    const float r = std::max(scene.radius(), 1e-3f);
    cam.position  = sc.position;
    cam.lookAlong(sc.forward);
    cam.vfovDeg   = sc.vfovDeg;
    cam.nearPlane = std::max(sc.nearPlane, r * 1e-5f);
    cam.farPlane  = std::max(sc.farPlane, r * 4.0f);
}

// USD camera by prim name (exact, then case-insensitive) or by index; -1 if not found.
int findUsdCamera(const Scene& scene, const std::string& key) {
    auto lower = [](std::string v) {
        for (char& c : v) c = char(std::tolower(static_cast<unsigned char>(c)));
        return v;
    };
    for (size_t i = 0; i < scene.cameras.size(); ++i)
        if (scene.cameras[i].name == key) return int(i);
    for (size_t i = 0; i < scene.cameras.size(); ++i)
        if (lower(scene.cameras[i].name) == lower(key)) return int(i);
    char* end = nullptr;
    const long n = std::strtol(key.c_str(), &end, 10);
    if (end && *end == '\0' && !key.empty() && n >= 0 && size_t(n) < scene.cameras.size()) return int(n);
    return -1;
}

void initCamera(Camera& cam, const Scene& scene, RenderSettings& s) {
    const float r = std::max(scene.radius(), 1e-3f);
    // Fly speed: a brisk walk in real-world units (USD metersPerUnit), so a single room
    // and a whole neighbourhood move at the same speed.  The scene-size clamp only kicks
    // in for non-human-scale scenes: crossing the scene (2r) takes between 4 s and ~7 min.
    constexpr double kWalkSpeedMetersPerSecond = 2.4;
    const double metersPerUnit = scene.metersPerUnit > 0.0 ? scene.metersPerUnit : 1.0;
    const float  walk = float(kWalkSpeedMetersPerSecond / metersPerUnit);
    s.moveSpeed = std::clamp(walk, r * 0.005f, r * 0.5f);
    std::printf("Fly speed: %.3g units/s (%.2f m/s)%s\n", s.moveSpeed, s.moveSpeed * metersPerUnit,
                s.moveSpeed != walk ? " - adjusted to the scene size" : "");
    s.livePosEpsilon = r * 1e-5f;
    if (scene.camera.valid) {
        applyUsdCamera(cam, scene.camera, scene);
    } else {
        const glm::vec3 c = scene.center();
        cam.position  = c + glm::vec3(0.0f, r * 0.25f, r * 1.4f);
        cam.lookAlong(c - cam.position);
        cam.nearPlane = r * 1e-4f;
        cam.farPlane  = r * 20.0f;
    }
}

}  // namespace

// ===========================================================================
int main(int argc, char** argv) {
    SDL_SetMainReady();
    CliOptions cli;
    if (!parseCli(argc, argv, cli)) {
        printUsage();
        return 1;
    }

    try {
        std::printf("GPU Path Tracer - OptiX %d.%d.%d\n", OPTIX_VERSION / 10000, (OPTIX_VERSION % 10000) / 100, OPTIX_VERSION % 100);

        // ---- CUDA device ---------------------------------------------------------
        cudaDeviceProp prop{};
        const int cudaDevice = selectBlackwellDevice(prop);
        std::printf("Using CUDA device %d: %s (sm_%d%d)\n", cudaDevice, prop.name, prop.major, prop.minor);

        // ---- SDL3 window + OpenGL 4.6 core -------------------------------------------
        if (!SDL_Init(SDL_INIT_VIDEO)) throw std::runtime_error(std::string("SDL_Init: ") + SDL_GetError());
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
        SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 0);

        SDL_Window* window = SDL_CreateWindow("GPU Path Tracer", cli.width, cli.height,
                                              SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
        if (!window) throw std::runtime_error(std::string("SDL_CreateWindow: ") + SDL_GetError());
        SDL_GLContext glctx = SDL_GL_CreateContext(window);
        if (!glctx) throw std::runtime_error(std::string("SDL_GL_CreateContext (4.6 core): ") + SDL_GetError());
        SDL_GL_MakeCurrent(window, glctx);
        if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(SDL_GL_GetProcAddress)))
            throw std::runtime_error("gladLoadGLLoader failed");
        if (!GLAD_GL_VERSION_4_6) throw std::runtime_error("OpenGL 4.6 is required");
        verifyInteropDevice(cudaDevice);

        RenderSettings settings;
        settings.vsync = !cli.noVsync;
        SDL_GL_SetSwapInterval(settings.vsync ? 1 : 0);

        HudOverlay hud;
        if (!hud.initialize(window, glctx)) throw std::runtime_error("ImGui initialisation failed");
        hud.visible = !cli.hideHud;

        // ---- Scene + OptiX build on a worker thread, with a progress screen ----------------
        // A large stage takes tens of seconds to load.  The window's thread must keep handling
        // window messages meanwhile (Windows marks a window "Not Responding" after 5 s without
        // them), so the load runs on a worker thread while this one draws a progress screen.
        // OpenGL and ImGui stay on this thread; the loader and the OptiX build only use CUDA,
        // which works from any thread once the device is selected there.
        const std::string sceneFileName = std::filesystem::path(cli.scenePath).filename().string();
        LoadProgress      progress;
        int               titlePercent = -1;
        auto drawLoadingFrame = [&]() {
            int w = 0, h = 0;
            SDL_GetWindowSizeInPixels(window, &w, &h);
            if (w <= 0 || h <= 0) {  // minimized: nothing to draw, and no vsync to wait on
                SDL_Delay(30);
                return;
            }
            const LoadProgress::Snapshot snap = progress.snapshot();
            glViewport(0, 0, w, h);
            glClearColor(0.08f, 0.09f, 0.11f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            hud.beginFrame();
            hud.drawLoadingScreen(sceneFileName, snap);
            hud.render();
            SDL_GL_SwapWindow(window);
            if (!settings.vsync) SDL_Delay(15);
            const int pct = int(100.0f * snap.overall);
            if (pct != titlePercent) {
                titlePercent = pct;
                const std::string title = "GPU Path Tracer - loading " + sceneFileName + " (" + std::to_string(pct) + "%)";
                SDL_SetWindowTitle(window, title.c_str());
            }
        };

        // Shares of the progress bar: the USD loader, then OptiX, then the GL preview uploads.
        constexpr float kLoaderEnd = 0.91f, kOptixInitEnd = 0.93f, kOptixBuildEnd = 0.99f;
        Scene         scene;
        OptixRenderer optix;
        {
            std::exception_ptr loadError;
            std::atomic<bool>  loadDone{false};
            std::thread        loader([&]() {
                try {
                    CUDA_CHECK(cudaSetDevice(cudaDevice));  // the CUDA device is per host thread
                    UsdLoadOptions lo;
                    lo.envOverride      = cli.envPath;
                    lo.transmissionMode = cli.transmissionMode;
                    lo.textureBudgetMB  = size_t(cli.textureBudgetMB);
                    lo.maxTextureSize   = cli.maxTextureSize;
                    lo.progress         = &progress;
                    lo.progressBegin    = 0.0f;
                    lo.progressEnd      = kLoaderEnd;
                    std::string err;
                    if (!loadUsdScene(cli.scenePath, lo, scene, err)) throw std::runtime_error(err);
                    progress.stage("Initializing OptiX (programs, pipeline, denoiser)", kLoaderEnd, kOptixInitEnd);
                    optix.initialize();
                    progress.stage("Building OptiX acceleration structures", kOptixInitEnd, kOptixBuildEnd);
                    optix.buildScene(scene, &progress);
                } catch (...) {
                    loadError = std::current_exception();
                }
                loadDone = true;
            });
            while (!loadDone) {
                SDL_Event e;
                while (SDL_PollEvent(&e)) {
                    hud.processEvent(e);
                    const bool quit = e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED ||
                                      (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_ESCAPE);
                    if (quit) {
                        // TinyUSDZ can't be interrupted mid-parse: leave without waiting for the loader.
                        std::printf("Load cancelled.\n");
                        std::fflush(stdout);
                        std::_Exit(0);
                    }
                }
                drawLoadingFrame();
            }
            loader.join();
            if (loadError) std::rethrow_exception(loadError);
        }

        // ---- OpenGL preview renderer (GL calls: this thread) ----------------------------------
        progress.stage("Uploading the OpenGL preview (textures, meshes)", kOptixBuildEnd, 1.0f);
        drawLoadingFrame();
        GlRasterizer raster;
        {
            std::string err;
            if (!raster.initialize(scene, prop.totalGlobalMem, err)) throw std::runtime_error(err);
        }

        if (cli.maxSpp > 0) settings.maxSpp = std::clamp(cli.maxSpp, 1, 1 << 20);
        if (cli.batchSpp > 0) settings.batchSpp = std::clamp(cli.batchSpp, 1, 256);
        if (cli.bounces > 0) settings.maxBounces = std::clamp(cli.bounces, 1, 32);
        if (cli.exposure < 1e8f) {
            settings.exposureEV   = cli.exposure;
            settings.autoExposure = false;
        }
        if (cli.noAutoExposure) settings.autoExposure = false;
        settings.envRotationDeg = cli.envRotation;
        if (cli.noDenoise) settings.denoiserEnabled = settings.showDenoised = false;
        if (cli.toneMapper >= 0) settings.toneMapper = ToneMapper(cli.toneMapper);

        optix.updateLighting(scene, settings);
        raster.updateLighting(scene, settings);

        Camera camera;
        initCamera(camera, scene, settings);
        // USD cameras: the default is the stage's first camera.  A camera's ev_exposure
        // (exporter user property) sets the exposure when auto exposure is off, unless
        // --exposure was given.
        int usdCamera = scene.cameras.empty() ? -1 : 0;
        if (!cli.usdCamera.empty()) {
            usdCamera = findUsdCamera(scene, cli.usdCamera);
            if (usdCamera < 0) {
                std::fprintf(stderr, "No USD camera '%s'. Cameras in the stage:\n", cli.usdCamera.c_str());
                for (size_t i = 0; i < scene.cameras.size(); ++i)
                    std::fprintf(stderr, "  %2zu  %s\n", i, scene.cameras[i].name.c_str());
                return 1;
            }
        }
        auto selectUsdCamera = [&](int index, bool takeExposure) {
            const SceneCamera& sc = scene.cameras[size_t(index)];
            applyUsdCamera(camera, sc, scene);
            if (takeExposure && !settings.autoExposure && std::isfinite(sc.exposureEV)) settings.exposureEV = sc.exposureEV;
            std::printf("Camera: %s", sc.name.c_str());
            if (std::isfinite(sc.exposureEV))
                std::printf("  (ev_exposure %+.2f EV%s)", sc.exposureEV,
                            !takeExposure ? ", overridden by --exposure"
                                          : (settings.autoExposure ? ", used when auto exposure is off" : ""));
            std::printf("\n");
        };
        // (--camera without --usd-camera is a free pose: keep the default exposure.)
        if (usdCamera >= 0 && !(cli.hasCamera && cli.usdCamera.empty())) selectUsdCamera(usdCamera, cli.exposure >= 1e8f);
        std::vector<std::string> usdCameraNames;
        for (const SceneCamera& sc : scene.cameras) usdCameraNames.push_back(sc.name);
        if (cli.hasCamera) {
            // Same up-axis conversion as the loader: Z-up (x, y, z) -> Y-up (x, z, -y).
            auto toWorld = [&](const float* v) {
                return scene.convertedFromZUp ? glm::vec3(v[0], v[2], -v[1]) : glm::vec3(v[0], v[1], v[2]);
            };
            camera.position = toWorld(cli.camera);
            camera.lookAlong(toWorld(cli.camera + 3) - camera.position);
        }

        int fbW = 0, fbH = 0;
        SDL_GetWindowSizeInPixels(window, &fbW, &fbH);
        optix.resize(fbW, fbH);
        raster.resizeDisplay(fbW, fbH);

        // ---- State machine ---------------------------------------------------------------------
        RenderMode mode = RenderMode::Raster;
        Camera     accumCamera = camera;   // camera the current accumulation belongs to
        int        batchProgress = 0;      // samples traced in the current batch
        double     msPerSpp = -1.0;        // adaptive launch sizing
        uint32_t   lastDenoiseBucket = 0;
        bool       needPresent = false;    // tone-map again (exposure / denoise toggle)
        bool       converged = false;
        bool       hasDisplayImage = false;
        float      lastBatchMs = 0.0f;
        double     mraysEma = 0.0;
        float      presentedExposure = settings.exposureEV;
        ToneMapper presentedTm = settings.toneMapper;
        bool       presentedDenoised = settings.showDenoised;

        // Auto exposure (core/AutoExposure.h): meterKey is the metered log2 luminance of the
        // image on screen; each frame the exposure eases towards the matching target.  The
        // first reading applies at once (no fade-in at startup), as does every reading in
        // scripted runs (--screenshot) so the saved image is deterministic.
        float              meterKey = NAN;
        bool               meterFirst = true;
        const bool         instantExposure = !cli.screenshotPath.empty();
        std::vector<float> meterCells;
        uint64_t           meteredVersion  = ~uint64_t(0);
        bool               meteredDenoised = false;
        auto takeMeter = [&](int gw, int gh) {
            const float key = meterCells.empty() ? NAN : meterLog2Luminance(meterCells.data(), gw, gh);
            if (!std::isfinite(key)) return;
            meterKey = key;
            if (settings.autoExposure && (meterFirst || instantExposure))
                settings.exposureEV = autoExposureTarget(key, settings.exposureCompEV);
            meterFirst = false;
        };

        bool   mouseCaptured = false, captureByRmb = false;
        int    framesInMode = 0;
        bool   screenshotRequested = false;
        bool   autoScreenshotDone = false;
        bool   running = true;

        auto enterMode = [&](RenderMode m) {
            if (m != RenderMode::Raster) {
                optix.resetAccumulation();
                accumCamera = camera;
                batchProgress = 0;
                lastDenoiseBucket = 0;
                converged = false;
                hasDisplayImage = false;
            }
            mode = m;
            settings.mode = m;
            framesInMode = 0;
        };
        auto setCapture = [&](bool on, bool byRmb) {
            mouseCaptured = on;
            captureByRmb  = on && byRmb;
            SDL_SetWindowRelativeMouseMode(window, on);
        };
        enterMode(cli.mode);

        auto presentToPbo = [&]() {
            // Meter only when the image itself changed (not on exposure-only re-presents).
            if (optix.imageVersion() != meteredVersion || settings.showDenoised != meteredDenoised) {
                int gw = 0, gh = 0;
                optix.meter(settings.showDenoised, meterCells, gw, gh);
                takeMeter(gw, gh);
                meteredVersion  = optix.imageVersion();
                meteredDenoised = settings.showDenoised;
            }
            uchar4* dst = raster.mapPbo(optix.stream());
            optix.present(dst, settings, settings.showDenoised);
            raster.unmapPbo(optix.stream());
            hasDisplayImage = true;
            presentedExposure = settings.exposureEV;
            presentedTm = settings.toneMapper;
            presentedDenoised = settings.showDenoised;
        };

        const auto tStart = std::chrono::steady_clock::now();
        auto       tPrev  = tStart;
        double     vramTimer = 0.0;
        size_t     vramFree = 0, vramTotal = 0;
        CUDA_CHECK(cudaMemGetInfo(&vramFree, &vramTotal));
        double     convergeStart = 0.0;
        uint64_t   raysThisConvergence = 0;
        double     gpuMsThisConvergence = 0.0;

        while (running) {
            const auto   tNow = std::chrono::steady_clock::now();
            const double dt   = std::min(std::chrono::duration<double>(tNow - tPrev).count(), 0.25);
            const double tSec = std::chrono::duration<double>(tNow - tStart).count();
            tPrev = tNow;

            // ---- Events -------------------------------------------------------------------
            bool  mouseMoved = false, resized = false;
            SDL_Event e;
            while (SDL_PollEvent(&e)) {
                hud.processEvent(e);
                switch (e.type) {
                    case SDL_EVENT_QUIT:
                    case SDL_EVENT_WINDOW_CLOSE_REQUESTED: running = false; break;
                    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: resized = true; break;
                    case SDL_EVENT_KEY_DOWN: {
                        const SDL_Keycode k = e.key.key;
                        // Esc quits (unless a HUD text field is being edited, where Esc cancels the edit).
                        if (k == SDLK_ESCAPE && !hud.wantsTextInput()) {
                            running = false;
                            break;
                        }
                        if (hud.wantsKeyboard() && !mouseCaptured) break;
                        // Exposure: '+' / '-' (main row or keypad), 0.25 EV per press, repeats while held;
                        // in auto mode they set the exposure compensation.  Tone mapping only, so
                        // it never restarts path-tracer accumulation.
                        if (k == SDLK_EQUALS || k == SDLK_PLUS || k == SDLK_KP_PLUS || k == SDLK_MINUS || k == SDLK_KP_MINUS) {
                            const float step = (k == SDLK_MINUS || k == SDLK_KP_MINUS) ? -0.25f : 0.25f;
                            if (settings.autoExposure)
                                settings.exposureCompEV = std::clamp(settings.exposureCompEV + step, -5.0f, 5.0f);
                            else
                                settings.exposureEV = std::clamp(settings.exposureEV + step, -10.0f, 10.0f);
                            break;
                        }
                        if (e.key.repeat) break;
                        if (k == SDLK_T) enterMode(RenderMode::Progressive);
                        else if (k == SDLK_L) enterMode(mode == RenderMode::Live ? RenderMode::Raster : RenderMode::Live);
                        else if (k == SDLK_R) enterMode(RenderMode::Raster);
                        else if (k == SDLK_F1 || k == SDLK_H) hud.visible = !hud.visible;
                        else if (k == SDLK_TAB) setCapture(!mouseCaptured, false);
                        else if (e.key.scancode == SDL_SCANCODE_GRAVE && (e.key.mod & SDL_KMOD_SHIFT)) setCapture(!mouseCaptured, false);
                        else if (k == SDLK_F12) screenshotRequested = true;
                        break;
                    }
                    case SDL_EVENT_MOUSE_BUTTON_DOWN:
                        if (e.button.button == SDL_BUTTON_RIGHT && !hud.wantsMouse() && !mouseCaptured) setCapture(true, true);
                        break;
                    case SDL_EVENT_MOUSE_BUTTON_UP:
                        if (e.button.button == SDL_BUTTON_RIGHT && captureByRmb) setCapture(false, false);
                        break;
                    case SDL_EVENT_MOUSE_MOTION:
                        if (mouseCaptured && (e.motion.xrel != 0.0f || e.motion.yrel != 0.0f)) {
                            camera.yaw   += e.motion.xrel * settings.mouseSensitivity;
                            camera.pitch -= e.motion.yrel * settings.mouseSensitivity;
                            camera.clampPitch();
                            mouseMoved = true;
                        }
                        break;
                    case SDL_EVENT_MOUSE_WHEEL:
                        if (!hud.wantsMouse() || mouseCaptured)
                            settings.speedMultiplier = std::clamp(settings.speedMultiplier * std::pow(1.2f, e.wheel.y), 0.01f, 100.0f);
                        break;
                    default: break;
                }
            }
            if (!running) break;

            // ---- Fly navigation (Blender style) ---------------------------------------------
            bool moved = false;
            if (!hud.wantsKeyboard() || mouseCaptured) {
                const bool* ks    = SDL_GetKeyboardState(nullptr);
                const bool  boost = ks[SDL_SCANCODE_LSHIFT] || ks[SDL_SCANCODE_RSHIFT];
                // Arrow keys look around (pan / tilt) for use without a mouse; Shift doubles the rate.
                const float lookX = float(ks[SDL_SCANCODE_RIGHT]) - float(ks[SDL_SCANCODE_LEFT]);
                const float lookY = float(ks[SDL_SCANCODE_UP]) - float(ks[SDL_SCANCODE_DOWN]);
                if (lookX != 0.0f || lookY != 0.0f) {
                    const float rate = glm::radians(settings.keyLookSpeedDeg) * (boost ? 2.0f : 1.0f) * float(dt);
                    camera.yaw   += lookX * rate;
                    camera.pitch += lookY * rate;
                    camera.clampPitch();
                    moved = true;
                }
                glm::vec3 dir(0.0f);
                const glm::vec3 fwd = camera.forward(), right = camera.right();
                if (ks[SDL_SCANCODE_W]) dir += fwd;
                if (ks[SDL_SCANCODE_S]) dir -= fwd;
                if (ks[SDL_SCANCODE_D]) dir += right;
                if (ks[SDL_SCANCODE_A]) dir -= right;
                if (ks[SDL_SCANCODE_E]) dir += glm::vec3(0, 1, 0);
                if (ks[SDL_SCANCODE_Q]) dir -= glm::vec3(0, 1, 0);
                if (glm::dot(dir, dir) > 0.0f) {
                    const float speed = settings.moveSpeed * settings.speedMultiplier * (boost ? 4.0f : 1.0f);
                    camera.position += glm::normalize(dir) * speed * float(dt);
                    moved = true;
                    // A USD camera's clip start (e.g. 1.27 m to look through a wall from behind
                    // it) belongs to its position: once the camera moves, clip at 5 cm at most.
                    const float navNear = float(0.05 / (scene.metersPerUnit > 0.0 ? scene.metersPerUnit : 1.0));
                    if (camera.nearPlane > navNear) camera.nearPlane = navNear;
                }
            }
            // Mode 2 auto-interrupt: any navigation drops back to the rasterizer immediately.
            if (mode == RenderMode::Progressive && (moved || mouseMoved)) enterMode(RenderMode::Raster);

            if (resized) {
                SDL_GetWindowSizeInPixels(window, &fbW, &fbH);
                if (fbW > 0 && fbH > 0) {
                    optix.resize(fbW, fbH);
                    raster.resizeDisplay(fbW, fbH);
                    if (mode != RenderMode::Raster) enterMode(mode);
                }
            }

            vramTimer -= dt;
            if (vramTimer <= 0.0) {
                cudaMemGetInfo(&vramFree, &vramTotal);
                vramTimer = 0.5;
            }

            // ---- Render ------------------------------------------------------------------------
            uint64_t raysThisFrame = 0;
            float    gpuMsThisFrame = 0.0f;
            const bool minimized = fbW <= 0 || fbH <= 0;

            auto traceChunk = [&](int wanted) {
                int k = wanted;
                if (msPerSpp > 0.0) k = std::clamp(int(settings.launchBudgetMs / msPerSpp), 1, wanted);
                else k = 1;  // first launch measures the cost of one sample
                const float ms = optix.trace(camera, settings, k);
                const double per = ms / double(k);
                msPerSpp = msPerSpp < 0.0 ? per : 0.7 * msPerSpp + 0.3 * per;
                raysThisFrame += optix.lastLaunchRays();
                gpuMsThisFrame += ms;
                raysThisConvergence += optix.lastLaunchRays();
                gpuMsThisConvergence += ms;
                return k;
            };
            auto denoiseBucket = [&]() { return optix.sampleCount() / uint32_t(std::max(settings.denoiseInterval, 1)); };

            // Auto exposure: the raster meter arrives a frame late (asynchronous read-back);
            // the path tracer's is taken in presentToPbo.
            {
                int gw = 0, gh = 0;
                if (raster.fetchMeter(meterCells, gw, gh) && mode == RenderMode::Raster) takeMeter(gw, gh);
            }
            if (settings.autoExposure && std::isfinite(meterKey))
                settings.exposureEV = adaptExposure(settings.exposureEV, autoExposureTarget(meterKey, settings.exposureCompEV),
                                                    float(dt), instantExposure ? 0.0f : settings.exposureAdaptSec);

            if (!minimized) {
                if (mode == RenderMode::Raster) {
                    raster.renderScene(scene, camera, settings, fbW, fbH, /*meter=*/true);
                } else {
                    if (mode == RenderMode::Live) {
                        if (cameraPositionDelta(camera, accumCamera) > settings.livePosEpsilon ||
                            cameraAngleDeltaDeg(camera, accumCamera) > settings.liveRotEpsilon) {
                            optix.resetAccumulation();
                            accumCamera = camera;
                            converged = false;
                            lastDenoiseBucket = 0;
                        }
                        if (optix.sampleCount() < uint32_t(settings.maxSpp)) {
                            if (optix.sampleCount() == 0) {
                                convergeStart = tSec;
                                raysThisConvergence = 0;
                                gpuMsThisConvergence = 0.0;
                            }
                            const int want = std::min(settings.liveSpp, settings.maxSpp - int(optix.sampleCount()));
                            traceChunk(want);
                            lastBatchMs = gpuMsThisFrame;
                            optix.resolve(accumCamera);
                            if (settings.denoiserEnabled) optix.denoise();
                            needPresent = true;
                            converged = optix.sampleCount() >= uint32_t(settings.maxSpp);
                        }
                    } else {  // Progressive
                        if (optix.sampleCount() < uint32_t(settings.maxSpp)) {
                            if (optix.sampleCount() == 0) {
                                convergeStart = tSec;
                                raysThisConvergence = 0;
                                gpuMsThisConvergence = 0.0;
                            }
                            const int remainingTotal = settings.maxSpp - int(optix.sampleCount());
                            const int remainingBatch = std::min(std::max(settings.batchSpp - batchProgress, 1), remainingTotal);
                            batchProgress += traceChunk(remainingBatch);
                            lastBatchMs += gpuMsThisFrame;
                            const bool done = optix.sampleCount() >= uint32_t(settings.maxSpp);
                            if (batchProgress >= settings.batchSpp || done || !hasDisplayImage) {
                                optix.resolve(accumCamera);
                                const uint32_t bucket = denoiseBucket();
                                if (settings.denoiserEnabled && (bucket > lastDenoiseBucket || done)) {
                                    optix.denoise();
                                    lastDenoiseBucket = bucket;
                                }
                                needPresent = true;
                                if (batchProgress >= settings.batchSpp || done) {
                                    batchProgress = 0;
                                    lastBatchMs = 0.0f;
                                }
                            }
                            if (done && !converged) {
                                converged = true;
                                const double sec = tSec - convergeStart;
                                std::printf("Converged: %u spp in %.2f s  (GPU %.1f ms, %.0f Mrays/s avg)\n",
                                            optix.sampleCount(), sec, gpuMsThisConvergence,
                                            gpuMsThisConvergence > 0 ? double(raysThisConvergence) / (gpuMsThisConvergence * 1e3) : 0.0);
                            }
                        }
                    }
                    if (settings.exposureEV != presentedExposure || settings.toneMapper != presentedTm ||
                        settings.showDenoised != presentedDenoised)
                        needPresent = true;
                    if (needPresent && optix.sampleCount() > 0) {
                        presentToPbo();
                        needPresent = false;
                    }
                    if (hasDisplayImage) raster.blitDisplay(fbW, fbH);
                    else raster.renderScene(scene, camera, settings, fbW, fbH);
                }

                // Screenshots are taken before the HUD is drawn.
                const bool autoShot = !cli.screenshotPath.empty() && !autoScreenshotDone &&
                                      ((mode == RenderMode::Raster && framesInMode >= 5) ||
                                       (mode != RenderMode::Raster && converged));
                if (screenshotRequested || autoShot) {
                    std::vector<uint8_t> px;
                    raster.readBackbuffer(fbW, fbH, px);
                    std::string path = cli.screenshotPath;
                    if (screenshotRequested || path.empty()) {
                        char name[64];
                        std::snprintf(name, sizeof(name), "screenshot_%lld.png", (long long)std::time(nullptr));
                        path = name;
                    }
                    std::string err;
                    if (writeImageRGBA8(path, px.data(), fbW, fbH, true, err))
                        std::printf("Saved %s  (exposure %+.2f EV%s)\n", path.c_str(), settings.exposureEV,
                                    settings.autoExposure ? ", auto" : "");
                    else std::fprintf(stderr, "Screenshot failed: %s\n", err.c_str());
                    if (autoShot) {
                        autoScreenshotDone = true;
                        if (cli.exitAfterScreenshot) running = false;
                    }
                    screenshotRequested = false;
                }
            }

            // ---- Telemetry ---------------------------------------------------------------------
            const double frameMs = dt * 1000.0;
            if (gpuMsThisFrame > 0.0f) {
                const double mr = double(raysThisFrame) / (double(gpuMsThisFrame) * 1e3);
                mraysEma = mraysEma <= 0.0 ? mr : 0.8 * mraysEma + 0.2 * mr;
            } else if (mode == RenderMode::Raster) {
                mraysEma = 0.0;
            }
            hud.pushSample(tSec, gpuMsThisFrame > 0.0f ? double(raysThisFrame) / (double(gpuMsThisFrame) * 1e3) : 0.0,
                           mode == RenderMode::Raster ? frameMs : std::max<double>(gpuMsThisFrame, frameMs));

            // ---- HUD ------------------------------------------------------------------------------
            if (!minimized) {
                hud.beginFrame();
                HudStats st;
                st.mode          = mode;
                st.spp           = optix.sampleCount();
                st.converged     = converged;
                st.denoisedShown = settings.showDenoised && optix.hasDenoised();
                st.denoisedSpp   = optix.denoisedSpp();
                st.denoiseMs     = optix.lastDenoiseMs();
                st.frameMs       = float(frameMs);
                st.batchMs       = mode == RenderMode::Live ? lastBatchMs : float(msPerSpp > 0 ? msPerSpp * settings.batchSpp : 0.0);
                st.mraysPerSec   = mraysEma;
                st.renderWidth   = fbW;
                st.renderHeight  = fbH;
                st.vramFree      = vramFree;
                st.vramTotal     = vramTotal;
                st.gpuName       = std::string(prop.name) + "  (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) + ")";
                st.denoiserModel = std::string("OptiX ") + optix.denoiser().modelName();
                st.denoiserTiled = optix.denoiser().tiled();
                st.denoiserTile  = optix.denoiser().tileSize();
                const auto& ms   = optix.memoryStats();
                st.blasBytes     = ms.blasBytes;
                st.tlasBytes     = ms.tlasBytes;
                st.textureBytes  = scene.stats.textureBytes + (scene.env.image ? scene.env.image->gpuBytes : 0);
                st.frameBytes    = ms.frameBytes;
                st.denoiserBytes = ms.denoiserBytes;
                st.uniqueMeshes  = scene.meshes.size();
                st.instances     = scene.instances.size();
                st.uniqueTris    = scene.stats.uniqueTriangles;
                st.instancedTris = scene.stats.instancedTriangles;
                st.emissiveTris  = scene.stats.emissiveTriangles;
                st.rasterDrawCalls = raster.lastDrawCalls();
                st.mouseCaptured = mouseCaptured;
                st.cameraNames   = &usdCameraNames;
                st.cameraIndex   = usdCamera;

                const HudActions act = hud.draw(settings, st);
                if (act.modeChanged) enterMode(act.newMode);
                if (act.lightingChanged) {
                    optix.updateLighting(scene, settings);
                    raster.updateLighting(scene, settings);
                }
                if (act.resetAccum && mode != RenderMode::Raster) enterMode(mode);
                if (act.denoiseNow && optix.sampleCount() > 0) {
                    optix.resolve(accumCamera);
                    optix.denoise();
                    settings.showDenoised = true;
                    needPresent = true;
                }
                if (act.cameraSelected >= 0 && size_t(act.cameraSelected) < scene.cameras.size()) {
                    usdCamera = act.cameraSelected;
                    selectUsdCamera(usdCamera, true);
                    needPresent = true;
                    enterMode(mode);  // new view: restart accumulation
                }
                if (act.screenshot) screenshotRequested = true;
                if (act.vsyncChanged) SDL_GL_SetSwapInterval(settings.vsync ? 1 : 0);
                // Re-converge when max spp is raised past the current count.
                if (converged && optix.sampleCount() < uint32_t(settings.maxSpp)) converged = false;
                hud.render();
            }

            SDL_GL_SwapWindow(window);
            ++framesInMode;

            static double titleTimer = 0.0;
            titleTimer -= dt;
            if (titleTimer <= 0.0) {
                char title[256];
                if (mode == RenderMode::Raster)
                    std::snprintf(title, sizeof(title), "GPU Path Tracer - %s - %.0f fps", modeName(mode).c_str(), 1000.0 / std::max(frameMs, 0.01));
                else
                    std::snprintf(title, sizeof(title), "GPU Path Tracer - %s - %u/%d spp - %.0f Mrays/s", modeName(mode).c_str(),
                                  optix.sampleCount(), settings.maxSpp, mraysEma);
                SDL_SetWindowTitle(window, title);
                titleTimer = 0.25;
            }
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        hud.shutdown();
        raster.destroy();
        SDL_GL_DestroyContext(glctx);
        SDL_DestroyWindow(window);
        SDL_Quit();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "\nFATAL: %s\n", ex.what());
        if (!cli.exitAfterScreenshot)  // no modal dialog in scripted / batch runs
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "GPU Path Tracer", ex.what(), nullptr);
        return 1;
    }
    return 0;
}
