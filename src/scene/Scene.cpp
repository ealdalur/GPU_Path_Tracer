#include "scene/Scene.h"

#include <algorithm>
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
