#include "scene/Scene.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gpt {

GpuImage::~GpuImage() {
    // Destruction may run after the CUDA context is gone at exit; ignore errors.
    if (tex) cudaDestroyTextureObject(tex);
    if (array) cudaFreeArray(array);
}

void EnvironmentLight::releaseDevice() {
    if (dFunc) cudaFree(dFunc);
    if (dCondCdf) cudaFree(dCondCdf);
    if (dRowIntegral) cudaFree(dRowIntegral);
    if (dMargCdf) cudaFree(dMargCdf);
    dFunc = dCondCdf = dRowIntegral = dMargCdf = nullptr;
    image.reset();
}

EnvironmentLight::~EnvironmentLight() { releaseDevice(); }

// A Lambertian emitter of radiance L and area A emits pi * L * A (one-sided rect / disk,
// or a sphere whose area is its whole surface); a point of intensity I emits 4 pi I.  A spot
// cone keeps the fraction of that inside the cone (softness ignored).
float LocalLight::power() const {
    const float lum = std::max(0.2126f * radiance.x + 0.7152f * radiance.y + 0.0722f * radiance.z, 0.0f);
    const float pi  = 3.14159265f;
    float flux = type == Point ? 4.0f * pi * lum : pi * lum * area;
    if (spot) {
        const float c = std::cos(std::clamp(coneAngleDeg, 0.0f, 180.0f) * pi / 180.0f);
        // Fraction of the emission within the cone: uniform over the sphere (sphere, point)
        // or cosine-weighted over the hemisphere (rect, disk; only the part in front counts).
        flux *= (type == Rect || type == Disk) ? (c > 0.0f ? 1.0f - c * c : 1.0f) : 0.5f * (1.0f - c);
    }
    return flux;
}

void Scene::computeBounds() {
    glm::vec3 lo(std::numeric_limits<float>::max());
    glm::vec3 hi(-std::numeric_limits<float>::max());
    for (const Instance& inst : instances) {
        const Mesh& m = meshes[inst.mesh];
        for (int c = 0; c < 8; ++c) {
            const glm::vec3 corner((c & 1) ? m.bmax.x : m.bmin.x, (c & 2) ? m.bmax.y : m.bmin.y,
                                   (c & 4) ? m.bmax.z : m.bmin.z);
            const glm::vec3 w = glm::vec3(inst.transform * glm::vec4(corner, 1.0f));
            lo = glm::min(lo, w);
            hi = glm::max(hi, w);
        }
    }
    if (instances.empty()) {
        lo = glm::vec3(-1.0f);
        hi = glm::vec3(1.0f);
    }
    bmin = lo;
    bmax = hi;
}

}  // namespace gpt
