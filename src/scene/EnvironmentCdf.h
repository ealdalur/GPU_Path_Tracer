#pragma once
// 2D marginal/conditional CDF for equirectangular environment importance sampling.
#include "scene/Scene.h"

namespace gpt {

// Builds func (= luminance * sin(theta)), per-row conditional CDFs, row integrals
// and the marginal CDF on the GPU from host RGBA float pixels (W x H, row 0 = +Y).
// Results are stored in env.dFunc / dCondCdf / dRowIntegral / dMargCdf / margIntegral.
void buildEnvironmentCdf(const float* hostRgba, int width, int height, EnvironmentLight& env);

// CPU summary statistics used by the rasterizer: dominant (sun) direction and
// radiance, and mean sky / ground radiance.
void computeEnvironmentStats(const float* hostRgba, int width, int height, EnvironmentLight& env);

// Analytic clear-sky with a solar disc, used when the USD stage has no dome light.
// Returns RGBA float pixels (width x height).
std::vector<float> makeProceduralSky(int width, int height, const glm::vec3& sunDir, float sunRadiance);

}  // namespace gpt
