#pragma once
// Automatic exposure: metering of a low-resolution luminance grid + eye-like adaptation.
//
// Both renderers produce a grid of cells (about 64 across), each holding the mean linear
// luminance of its pixels before exposure.  Averaging linear values first keeps a noisy
// path-traced image unbiased; the statistics are then taken in log space:
//   * centre-weighted (like a camera's centre-weighted average metering),
//   * the darkest 10% and brightest 10% of the weight are ignored, so a sun disc, a lamp
//     or a black corner can't swing the exposure,
//   * the trimmed log-average ("key") is placed on mid-grey 0.18.
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace gpt {

constexpr int   kMeterCellsAcross  = 64;
constexpr float kMeterMinLog2      = -16.0f;  // luminance floor for black cells
constexpr float kAutoExposureMinEV = -10.0f;  // same range as the manual slider
constexpr float kAutoExposureMaxEV = 10.0f;

// Grid size for a w x h image: kMeterCellsAcross columns, rows by aspect.
inline void meterGridSize(int w, int h, int& gw, int& gh) {
    gw = std::max(1, std::min(kMeterCellsAcross, w));
    gh = std::max(1, std::min(h, int(std::lround(double(gw) * h / std::max(w, 1)))));
}

// Trimmed, centre-weighted mean of log2(luminance) over the grid (row-major, any row order).
// Returns NaN if no cell is usable.
inline float meterLog2Luminance(const float* cells, int gw, int gh) {
    std::vector<std::pair<float, float>> v;  // (log2 L, weight)
    v.reserve(size_t(gw) * gh);
    float total = 0.0f;
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) {
            const float L = cells[size_t(y) * gw + x];
            if (!(L >= 0.0f) || !std::isfinite(L)) continue;
            const float u = (x + 0.5f) / gw - 0.5f, r = (y + 0.5f) / gh - 0.5f;
            const float w = 0.25f + 0.75f * std::exp(-(u * u + r * r) / (2.0f * 0.2f * 0.2f));
            v.emplace_back(std::max(std::log2(L), kMeterMinLog2), w);
            total += w;
        }
    if (v.empty() || total <= 0.0f) return NAN;
    std::sort(v.begin(), v.end());
    const float lo = 0.10f * total, hi = 0.90f * total;
    double sum = 0.0, wsum = 0.0;
    float  cum = 0.0f;
    for (const auto& [l, w] : v) {
        const float a = std::max(cum, lo), b = std::min(cum + w, hi);
        if (b > a) {
            sum += double(l) * (b - a);
            wsum += b - a;
        }
        cum += w;
    }
    return wsum > 0.0 ? float(sum / wsum) : v[v.size() / 2].first;
}

// Exposure (EV) that puts the metered key on mid-grey, plus the user's compensation.
inline float autoExposureTarget(float log2Key, float compensationEV) {
    return std::clamp(std::log2(0.18f) - log2Key + compensationEV, kAutoExposureMinEV, kAutoExposureMaxEV);
}

// Eases ev towards target with time constant tauSec when the view gets brighter, and
// twice as slowly when it gets darker (eyes and cameras adapt to the dark more slowly).
// tauSec <= 0 jumps straight to the target.
inline float adaptExposure(float ev, float target, float dtSec, float tauSec) {
    if (!(tauSec > 0.0f)) return target;
    const float tau  = target < ev ? tauSec : 2.0f * tauSec;
    const float next = ev + (target - ev) * (1.0f - std::exp(-dtSec / tau));
    return std::abs(target - next) < 0.01f ? target : next;
}

}  // namespace gpt
