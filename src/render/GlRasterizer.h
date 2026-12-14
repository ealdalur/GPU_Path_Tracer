#pragma once
// ============================================================================
//  OpenGL 4.6 navigation renderer (Mode 1) + CUDA/GL interop display path.
//   - PBR-lite: albedo / normal / roughness / metallic / emissive maps
//   - hemisphere sky/ground ambient from the dome light + one sun with PCF
//     shadow mapping (sun = UsdLuxDistantLight or the HDR's solar disc)
//   - shared GL_PIXEL_UNPACK_BUFFER registered with CUDA; the path tracer's
//     tone-mapped output is blitted with a fullscreen-triangle shader
// ============================================================================
#include "core/Camera.h"
#include "core/RenderSettings.h"
#include "scene/Scene.h"

#include <cuda_runtime.h>
#include <glad/glad.h>

#include <string>
#include <vector>

struct cudaGraphicsResource;

namespace gpt {

class GlRasterizer {
public:
    GlRasterizer() = default;
    ~GlRasterizer();
    GlRasterizer(const GlRasterizer&)            = delete;
    GlRasterizer& operator=(const GlRasterizer&) = delete;

    bool initialize(const Scene& scene, size_t vramBytes, std::string& err);
    void destroy();

    // Sun & ambient derived from the scene lights (call when env rotation/intensity changes).
    void updateLighting(const Scene& scene, const RenderSettings& s);

    // Draws into an offscreen target (colour + pre-exposure luminance) and blits the colour
    // to the default framebuffer.  If meter, the luminance is reduced to an auto-exposure
    // grid and read back asynchronously (see fetchMeter).
    void renderScene(const Scene& scene, const Camera& cam, const RenderSettings& s, int vpWidth, int vpHeight,
                     bool meter = false);
    // Latest auto-exposure grid (mean linear luminance per cell) once the GPU has finished
    // it, usually one frame after renderScene.  Returns false if none is ready.  With wait,
    // blocks until the pending read-back (if any) is done instead.
    bool fetchMeter(std::vector<float>& cells, int& gw, int& gh, bool wait = false);

    // ---- Interop display (path tracer output) ----------------------------------
    void    resizeDisplay(int width, int height);  // PBO + texture at render resolution
    uchar4* mapPbo(cudaStream_t stream);           // CUDA writes RGBA8 here
    void    unmapPbo(cudaStream_t stream);         // ... then the PBO is copied into the display texture
    void    blitDisplay(int vpWidth, int vpHeight);
    int     displayWidth() const { return dispW_; }
    int     displayHeight() const { return dispH_; }

    // Reads the current back buffer (RGBA8, bottom-up).
    void readBackbuffer(int width, int height, std::vector<uint8_t>& rgba) const;

    int    lastDrawCalls() const { return drawCalls_; }
    size_t textureBytes() const { return texBytes_; }

private:
    struct GlMesh {
        GLuint vao = 0, vbo = 0, ebo = 0;
        bool   hasGlass = false;
    };

    void   createShadowMap(int size);
    void   ensureSceneTarget(int width, int height);
    void   createSkyTexture(const Scene& scene);
    void   renderShadowPass(const Scene& scene);
    void   drawInstances(const Scene& scene, GLuint program, bool shadowPass, bool glassPass, const glm::mat4& viewProj);
    void   bindMaterial(const Scene& scene, const Material& m, GLuint program, bool shadowPass);
    GLuint texFor(int image) const;

    struct MaterialUniforms {
        GLint hasTex = -1, channel = -1, uvRow0 = -1, uvRow1 = -1, texScale = -1, texBias = -1;
        GLint alphaCutoff = -1, opacity = -1, baseColor = -1, emissive = -1, metallic = -1, roughness = -1;
        GLint transmission = -1, model = -1, normalMat = -1, hasNormals = -1;
        void query(GLuint program);
    };
    const MaterialUniforms& uniformsFor(GLuint program) const { return program == progShadow_ ? shadowU_ : sceneU_; }

    GLuint progScene_ = 0, progShadow_ = 0, progBlit_ = 0, progSky_ = 0, blitVao_ = 0;
    MaterialUniforms sceneU_, shadowU_;
    std::vector<GlMesh> meshes_;
    std::vector<GLuint> textures_;
    std::vector<int>    texChannels_;
    GLuint whiteTex_ = 0, flatNormalTex_ = 0;
    size_t texBytes_ = 0;

    GLuint shadowFbo_ = 0, shadowTex_ = 0;
    int    shadowSize_ = 2048;
    glm::mat4 lightViewProj_{1.0f};
    glm::vec3 sunDir_{0.3f, 0.8f, 0.2f}, sunIrradiance_{3.0f}, skyColor_{0.6f}, groundColor_{0.2f};
    bool      shadowDirty_ = true;

    // Sky background (dome HDR resampled to <= 2048 x 1024 RGBA16F, + DistantLight disc)
    GLuint    skyTex_ = 0;
    glm::mat3 skyWorldToLocal_{1.0f};
    glm::vec3 skyTint_{0.0f};         // 0 = no visible dome
    glm::vec4 sunDisc_{0, 1, 0, 2};   // direction, cos(half angle); w > 1 = no disc
    glm::vec3 sunDiscRadiance_{0.0f};

    // Unshadowed preview lights: local lights and the distant lights after the first
    std::vector<glm::vec4> ptPos_, ptDir_;
    std::vector<glm::vec3> ptI_;
    std::vector<glm::vec2> ptSpot_;

    // Interop
    GLuint pbo_ = 0, dispTex_ = 0;
    int    dispW_ = 0, dispH_ = 0;
    cudaGraphicsResource* pboRes_ = nullptr;

    // Offscreen scene target: RGBA8 colour, R32F luminance (mipmapped, for the meter), depth
    GLuint sceneFbo_ = 0, sceneColor_ = 0, sceneLum_ = 0, sceneDepth_ = 0;
    int    sceneW_ = 0, sceneH_ = 0, meterLevel_ = 0;
    GLuint meterPbo_ = 0;
    GLsync meterFence_ = nullptr;
    int    meterW_ = 0, meterH_ = 0;  // size of the pending read-back

    int drawCalls_ = 0;
};

}  // namespace gpt
