#pragma once
// Shared camera used by both render modes (raster, progressive path tracing).
// World space is Y-up, right-handed (the USD loader converts Z-up stages).
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace gpt {

struct Camera {
    glm::vec3 position{0.0f, 1.6f, 5.0f};
    float     yaw   = 0.0f;   // radians, rotation about +Y. yaw = 0 looks down -Z.
    float     pitch = 0.0f;   // radians, clamped to +-89 deg
    float     vfovDeg = 50.0f;
    float     nearPlane = 0.05f;
    float     farPlane  = 5000.0f;

    static constexpr float kMaxPitch = glm::radians(89.0f);

    glm::vec3 forward() const {
        const float cp = std::cos(pitch);
        return glm::normalize(glm::vec3(cp * std::sin(yaw), std::sin(pitch), -cp * std::cos(yaw)));
    }
    glm::vec3 right() const { return glm::normalize(glm::cross(forward(), glm::vec3(0, 1, 0))); }
    glm::vec3 up() const { return glm::normalize(glm::cross(right(), forward())); }

    void clampPitch() { pitch = std::clamp(pitch, -kMaxPitch, kMaxPitch); }

    // Orient the camera to look along an arbitrary direction.
    void lookAlong(const glm::vec3& dirIn) {
        const glm::vec3 d = glm::normalize(dirIn);
        pitch = std::asin(std::clamp(d.y, -1.0f, 1.0f));
        yaw   = std::atan2(d.x, -d.z);
        clampPitch();
    }

    glm::mat4 viewMatrix() const { return glm::lookAt(position, position + forward(), glm::vec3(0, 1, 0)); }
    glm::mat4 projMatrix(float aspect) const {
        return glm::perspective(glm::radians(vfovDeg), aspect, nearPlane, farPlane);
    }

    // Pinhole basis for the path tracer: dir = normalize(W + sx*U + sy*V), sx,sy in [-1,1].
    void rayBasis(float aspect, glm::vec3& U, glm::vec3& V, glm::vec3& W) const {
        const float tanHalf = std::tan(glm::radians(vfovDeg) * 0.5f);
        W = forward();
        U = right() * tanHalf * aspect;
        V = up() * tanHalf;
    }
};

// Pose delta helpers used by the path tracer's accumulation-reset test.
inline float cameraPositionDelta(const Camera& a, const Camera& b) { return glm::length(a.position - b.position); }
inline float cameraAngleDeltaDeg(const Camera& a, const Camera& b) {
    const float c = std::clamp(glm::dot(a.forward(), b.forward()), -1.0f, 1.0f);
    return glm::degrees(std::acos(c)) + std::abs(a.vfovDeg - b.vfovDeg);
}

}  // namespace gpt
