#include "ui/HudOverlay.h"

#include <imgui.h>
#include <imgui_impl_opengl3.h>
#include <imgui_impl_sdl3.h>
#include <implot.h>

#include <algorithm>
#include <cstdio>

namespace gpt {
namespace {

std::string mb(size_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f MB", double(bytes) / (1024.0 * 1024.0));
    return buf;
}

bool sliderIntLog(const char* label, int* v, int lo, int hi) {
    return ImGui::SliderInt(label, v, lo, hi, "%d", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
}

}  // namespace

bool HudOverlay::initialize(SDL_Window* window, SDL_GLContext context) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = "gpu_path_tracer_imgui.ini";
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.FrameRounding  = 3.0f;
    style.Colors[ImGuiCol_WindowBg].w = 0.86f;

    const float scale = SDL_GetWindowDisplayScale(window);
    if (scale > 1.0f) {
        style.ScaleAllSizes(scale);
        style.FontScaleDpi = scale;
    }
    if (!ImGui_ImplSDL3_InitForOpenGL(window, context)) return false;
    if (!ImGui_ImplOpenGL3_Init("#version 460")) return false;
    initialized_ = true;
    return true;
}

void HudOverlay::shutdown() {
    if (!initialized_) return;
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    initialized_ = false;
}

bool HudOverlay::processEvent(const SDL_Event& e) {
    ImGui_ImplSDL3_ProcessEvent(&e);
    return false;
}
bool HudOverlay::wantsMouse() const { return visible && ImGui::GetIO().WantCaptureMouse; }
bool HudOverlay::wantsKeyboard() const { return visible && ImGui::GetIO().WantCaptureKeyboard; }
bool HudOverlay::wantsTextInput() const { return visible && ImGui::GetIO().WantTextInput; }

void HudOverlay::beginFrame() {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
}

void HudOverlay::drawLoadingScreen(const std::string& fileName, const LoadProgress::Snapshot& p) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float          em = ImGui::GetFontSize();
    const float          w  = std::min(vp->WorkSize.x * 0.8f, 46.0f * em);
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
                            ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(w, 0.0f), ImGuiCond_Always);
    ImGui::Begin("##loading", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing);
    ImGui::Text("Loading %s", fileName.c_str());
    ImGui::Spacing();
    char pct[16];
    std::snprintf(pct, sizeof(pct), "%.0f%%", 100.0f * p.overall);
    ImGui::ProgressBar(p.overall, ImVec2(-1.0f, 0.0f), pct);
    ImGui::Spacing();
    ImGui::Text("%s", p.title.empty() ? "Starting..." : p.title.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("(%.1f s)", p.stageElapsed);
    // The detail line changes many times a second; clip it to one line so the box keeps its size.
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::PushClipRect(ImGui::GetCursorScreenPos(),
                        ImVec2(ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x,
                               ImGui::GetCursorScreenPos().y + ImGui::GetTextLineHeightWithSpacing()),
                        true);
    ImGui::TextUnformatted(p.detail.empty() ? " " : p.detail.c_str());
    ImGui::PopClipRect();
    ImGui::PopStyleColor();
    ImGui::Spacing();
    ImGui::TextDisabled("Elapsed %.1f s", p.elapsed);
    ImGui::End();
}

void HudOverlay::render() {
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

void HudOverlay::pushSample(double timeSec, double mraysPerSec, double frameMs) {
    t_[head_]     = float(timeSec);
    mrays_[head_] = float(mraysPerSec);
    ms_[head_]    = float(frameMs);
    head_  = (head_ + 1) % kHistory;
    count_ = std::min(count_ + 1, kHistory);
}

HudActions HudOverlay::draw(RenderSettings& s, const HudStats& st) {
    HudActions a;
    if (!visible) return a;

    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(430, 0), ImGuiCond_FirstUseEver);
    // NoFocusOnAppearing: the window would otherwise take keyboard focus at startup (and
    // when re-shown with F1/H), and with keyboard navigation enabled that captures the
    // keyboard, so WASD/arrows would do nothing until the user clicked the view.
    if (!ImGui::Begin("GPU Path Tracer  [F1/H]", &visible, ImGuiWindowFlags_NoFocusOnAppearing)) {
        ImGui::End();
        return a;
    }

    // ---- Mode -----------------------------------------------------------------
    const char* modes[] = {"OpenGL Raster", "Progressive Path Trace [T]", "Live Path Trace [L]"};
    int mode = int(s.mode);
    if (ImGui::Combo("Render Mode", &mode, modes, 3)) {
        a.modeChanged = true;
        a.newMode = RenderMode(mode);
    }
    if (st.mode != RenderMode::Raster) {
        const float frac = float(std::min<uint32_t>(st.spp, uint32_t(s.maxSpp))) / float(std::max(s.maxSpp, 1));
        char overlay[96];
        std::snprintf(overlay, sizeof(overlay), "%u / %d spp%s", st.spp, s.maxSpp, st.converged ? "  (converged)" : "");
        ImGui::ProgressBar(frac, ImVec2(-1, 0), overlay);
        if (st.denoisedShown) ImGui::TextDisabled("Showing AI-denoised result @ %u spp (%.1f ms)", st.denoisedSpp, st.denoiseMs);
        else ImGui::TextDisabled("Showing raw accumulation");
    } else {
        ImGui::TextDisabled("Raster: %d draw calls   |   T = progressive, L = live", st.rasterDrawCalls);
    }

    // ---- USD cameras ----------------------------------------------------------------
    if (st.cameraNames && !st.cameraNames->empty()) {
        const auto& names = *st.cameraNames;
        const char* current = st.cameraIndex >= 0 ? names[size_t(st.cameraIndex)].c_str() : "-";
        if (ImGui::BeginCombo("USD Camera", current)) {
            for (int i = 0; i < int(names.size()); ++i) {
                if (ImGui::Selectable(names[size_t(i)].c_str(), i == st.cameraIndex)) a.cameraSelected = i;
            }
            ImGui::EndCombo();
        }
        ImGui::SetItemTooltip("Jump to a camera from the stage (and its ev_exposure, if authored).");
    }

    // ---- Path tracing -----------------------------------------------------------
    if (ImGui::CollapsingHeader("Path Tracing", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (sliderIntLog("Max Rays Per Pixel (max_spp)", &s.maxSpp, 16, 16384)) {}
        if (sliderIntLog("Batch Size (batch_spp)", &s.batchSpp, 1, 256)) {}
        ImGui::SliderInt("Live spp / frame", &s.liveSpp, 1, 4);
        if (ImGui::SliderInt("Max Bounce Depth", &s.maxBounces, 2, 16)) a.resetAccum = true;
        if (ImGui::SliderFloat("Firefly Clamp", &s.fireflyClamp, 0.0f, 100.0f, s.fireflyClamp <= 0.0f ? "off" : "%.1f",
                               ImGuiSliderFlags_Logarithmic))
            a.resetAccum = true;
        ImGui::SliderFloat("Launch budget (ms)", &s.launchBudgetMs, 5.0f, 500.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Upper bound on a single optixLaunch (keeps the Windows TDR watchdog happy and\n"
                              "lets navigation abort a batch immediately). Batches are split automatically.");
    }

    // ---- Denoiser -----------------------------------------------------------------
    if (ImGui::CollapsingHeader("AI Denoiser", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Enabled", &s.denoiserEnabled);
        ImGui::SameLine();
        ImGui::Checkbox("Show Denoised (vs. Raw)", &s.showDenoised);
        sliderIntLog("Denoise Interval (denoise_spp)", &s.denoiseInterval, 16, 1024);
        if (ImGui::Button("Denoise Now")) a.denoiseNow = true;
        ImGui::SameLine();
        ImGui::TextDisabled("%s%s", st.denoiserModel.c_str(),
                            st.denoiserTiled ? (" | tiled " + std::to_string(st.denoiserTile) + "px").c_str() : "");
    }

    // ---- Display ---------------------------------------------------------------------
    if (ImGui::CollapsingHeader("Display", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Auto Exposure", &s.autoExposure);
        ImGui::SetItemTooltip("Meters the view (centre-weighted, ignoring the darkest and brightest 10%%)\n"
                              "and adapts the exposure like a camera or the eye. Turning it off keeps\n"
                              "the current exposure.");
        if (s.autoExposure) {
            ImGui::SameLine();
            ImGui::TextDisabled("%+.2f EV", s.exposureEV);
            ImGui::SliderFloat("Exposure Comp. (EV)", &s.exposureCompEV, -5.0f, 5.0f, "%+.2f");
            ImGui::SetItemTooltip("Brighter (+) or darker (-) than mid-grey. Keys + / - adjust it too.");
            ImGui::SliderFloat("Adaptation (s)", &s.exposureAdaptSec, 0.05f, 5.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
            ImGui::SetItemTooltip("Time constant towards a brighter view; adapting to a darker view takes twice as long.");
        } else {
            ImGui::SliderFloat("Exposure (EV)", &s.exposureEV, -10.0f, 10.0f, "%+.2f");
        }
        const char* tms[] = {"ACES Filmic", "AgX", "Linear (clamp)"};
        int tm = int(s.toneMapper);
        if (ImGui::Combo("Tone Mapper", &tm, tms, 3)) s.toneMapper = ToneMapper(tm);
        if (ImGui::Checkbox("VSync", &s.vsync)) a.vsyncChanged = true;
        ImGui::SameLine();
        if (ImGui::Button("Screenshot (F12)")) a.screenshot = true;
    }

    // ---- Environment -------------------------------------------------------------------
    if (ImGui::CollapsingHeader("Environment / Lighting")) {
        if (ImGui::SliderFloat("Dome Intensity x", &s.envIntensityScale, 0.0f, 16.0f, "%.3f", ImGuiSliderFlags_Logarithmic)) {
            a.lightingChanged = true;
            a.resetAccum = true;
        }
        if (ImGui::SliderFloat("Dome Rotation (deg)", &s.envRotationDeg, -180.0f, 180.0f, "%.1f")) {
            a.lightingChanged = true;
            a.resetAccum = true;
        }
        if (ImGui::Checkbox("Dome visible to camera", &s.envVisibleToCamera)) {
            a.lightingChanged = true;
            a.resetAccum = true;
        }
        ImGui::Separator();
        ImGui::Checkbox("Raster shadows", &s.rasterShadows);
        if (ImGui::SliderFloat("Raster sun x", &s.rasterSunScale, 0.0f, 4.0f)) a.lightingChanged = true;
        if (ImGui::SliderFloat("Raster ambient x", &s.rasterAmbient, 0.0f, 4.0f)) a.lightingChanged = true;
    }

    // ---- Navigation / live ---------------------------------------------------------------
    if (ImGui::CollapsingHeader("Navigation & Live Mode")) {
        ImGui::SliderFloat("Fly speed (units/s)", &s.moveSpeed, 0.01f, 100.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Speed multiplier", &s.speedMultiplier, 0.05f, 50.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Mouse sensitivity", &s.mouseSensitivity, 0.0005f, 0.01f, "%.4f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Arrow-key look (deg/s)", &s.keyLookSpeedDeg, 10.0f, 360.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Live pos epsilon", &s.livePosEpsilon, 0.0f, 0.1f, "%.4f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Live rot epsilon (deg)", &s.liveRotEpsilon, 0.0f, 2.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
        ImGui::TextDisabled("RMB hold / Tab / Shift+~ : capture mouse   WASD QE : fly\n"
                            "Arrow keys : pan / tilt   Scroll : speed   Shift : x4 boost\n"
                            "T / L / R : modes   + / - : exposure   F12 : screenshot   Esc : quit");
    }

    // ---- Telemetry ---------------------------------------------------------------------------
    if (ImGui::CollapsingHeader("Telemetry", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("%s", st.gpuName.c_str());
        const size_t used = st.vramTotal - st.vramFree;
        const float  frac = st.vramTotal ? float(used) / float(st.vramTotal) : 0.0f;
        const ImVec4 col  = frac > 0.9f ? ImVec4(0.9f, 0.2f, 0.2f, 1) : (frac > 0.75f ? ImVec4(0.9f, 0.7f, 0.2f, 1) : ImVec4(0.3f, 0.75f, 0.35f, 1));
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, col);
        char vram[96];
        std::snprintf(vram, sizeof(vram), "VRAM %.2f / %.2f GB", used / 1073741824.0, st.vramTotal / 1073741824.0);
        ImGui::ProgressBar(frac, ImVec2(-1, 0), vram);
        ImGui::PopStyleColor();
        ImGui::TextDisabled("BLAS %s  TLAS %s  Tex %s  FB %s  Denoiser %s", mb(st.blasBytes).c_str(), mb(st.tlasBytes).c_str(),
                            mb(st.textureBytes).c_str(), mb(st.frameBytes).c_str(), mb(st.denoiserBytes).c_str());
        ImGui::Text("%dx%d   %.2f ms/frame (%.0f fps)   batch %.1f ms   %.0f Mrays/s", st.renderWidth, st.renderHeight,
                    st.frameMs, st.frameMs > 0 ? 1000.0f / st.frameMs : 0.0f, st.batchMs, st.mraysPerSec);
        ImGui::TextDisabled("%zu BLAS, %zu instances, %.2fM unique / %.2fM instanced tris, %zu emissive",
                            st.uniqueMeshes, st.instances, st.uniqueTris / 1e6, st.instancedTris / 1e6, st.emissiveTris);

        if (count_ > 1 && ImPlot::BeginPlot("##telemetry", ImVec2(-1, 13.0f * ImGui::GetFontSize()))) {
            const int   newest = (head_ - 1 + kHistory) % kHistory;
            const int   oldest = (head_ - count_ + kHistory) % kHistory;
            const float tMax = t_[newest];
            const float tMin = std::min(t_[oldest], tMax - 1.0f);
            float maxR = 1.0f, maxMs = 1.0f;
            for (int i = 0; i < count_; ++i) {
                const int k = (oldest + i) % kHistory;
                maxR  = std::max(maxR, mrays_[k]);
                maxMs = std::max(maxMs, ms_[k]);
            }
            ImPlot::SetupAxis(ImAxis_X1, "s", ImPlotAxisFlags_NoLabel);
            ImPlot::SetupAxis(ImAxis_Y1, "Mrays/s");
            ImPlot::SetupAxis(ImAxis_Y2, "ms", ImPlotAxisFlags_AuxDefault);
            ImPlot::SetupAxisLimits(ImAxis_X1, tMin, tMax, ImPlotCond_Always);
            ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, maxR * 1.15, ImPlotCond_Always);
            ImPlot::SetupAxisLimits(ImAxis_Y2, 0.0, maxMs * 1.15, ImPlotCond_Always);
            ImPlot::SetupLegend(ImPlotLocation_NorthWest);

            ImPlotSpec spec;
            spec.Offset     = (count_ == kHistory) ? head_ : 0;
            spec.LineWeight = 2.0f;
            ImPlot::SetAxes(ImAxis_X1, ImAxis_Y1);
            ImPlot::PlotLine("Mrays/s", t_.data(), mrays_.data(), count_, spec);
            ImPlot::SetAxes(ImAxis_X1, ImAxis_Y2);
            ImPlot::PlotLine("Frame/Batch ms", t_.data(), ms_.data(), count_, spec);
            ImPlot::EndPlot();
        }
    }
    ImGui::End();
    return a;
}

}  // namespace gpt
