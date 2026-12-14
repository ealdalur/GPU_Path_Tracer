#include "render/GlRasterizer.h"

#include <glad/glad.h>  // must precede cuda_gl_interop.h
#include <cuda_gl_interop.h>

#include "core/AutoExposure.h"
#include "core/CudaCheck.h"
#include "render/PostProcess.h"

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gpt {
namespace {

// ---------------------------------------------------------------------------
//  GLSL
// ---------------------------------------------------------------------------
const char* kToneMapGLSL = R"GLSL(
vec3 acesFitted(vec3 c) {
    const mat3 inM = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    const mat3 outM = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    vec3 v = inM * c;
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return outM * (a / b);
}
vec3 agx(vec3 c) {
    const mat3 m = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                        0.0784335999999992, 0.878468636469772, 0.0784336,
                        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 mi = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                         -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                         -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minEv = -12.47393, maxEv = 4.026069;
    vec3 v = clamp(log2(max(m * c, vec3(1e-10))), minEv, maxEv);
    v = (v - minEv) / (maxEv - minEv);
    vec3 v2 = v * v, v4 = v2 * v2;
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
    return pow(max(mi * v, vec3(0.0)), vec3(2.2));
}
vec3 srgbOetf(vec3 x) {
    x = clamp(x, 0.0, 1.0);
    return mix(12.92 * x, 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), x));
}
)GLSL";

const char* kSceneVS = R"GLSL(
#version 460 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
uniform mat4 uModel;
uniform mat3 uNormalMat;
uniform mat4 uViewProj;
uniform mat4 uLightViewProj;
out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out vec4 vLightPos;
void main() {
    vec4 wp   = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vNormal   = uNormalMat * aNormal;
    vUV       = aUV;
    vLightPos = uLightViewProj * wp;
    gl_Position = uViewProj * wp;
}
)GLSL";

const char* kSceneFS = R"GLSL(
#version 460 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in vec4 vLightPos;
layout(location = 0) out vec4  fragColor;
layout(location = 1) out float fragLum;   // linear luminance before exposure (auto-exposure meter)

// Texture slots: 0 base, 1 normal, 2 roughness, 3 metallic, 4 emissive, 5 opacity
uniform sampler2D tTex[6];
uniform int   uHasTex[6];
uniform int   uChannel[6];
uniform vec3  uUvRow0[6];
uniform vec3  uUvRow1[6];
uniform vec4  uTexScale[6];
uniform vec4  uTexBias[6];
uniform sampler2DShadow tShadow;

uniform vec3  uBaseColor;
uniform vec3  uEmissive;
uniform float uMetallic;
uniform float uRoughness;
uniform float uOpacity;
uniform float uAlphaCutoff;   // > 0 => cut-out
uniform float uTransmission;  // thin glass
uniform int   uHasNormals;

uniform vec3  uCamPos;
uniform vec3  uSunDir;
uniform vec3  uSunIrradiance;
uniform vec3  uSkyColor;
uniform vec3  uGroundColor;
uniform int   uShadows;
uniform float uExposure;
uniform int   uToneMapper;
uniform float uShadowTexel;
// Local lights (rect / disk / sphere) and extra distant lights, unshadowed.
uniform int   uNumPt;
uniform vec4  uPtPos[8];   // position (w = 1: one-sided rect / disk, 2: distant - xyz is the direction)
uniform vec4  uPtDir[8];   // emission normal (one-sided), w = minimum distance^2 (light size)
uniform vec3  uPtI[8];     // radiance * area (radiant intensity along the normal); irradiance for distant
uniform vec2  uPtSpot[8];  // spot cone around uPtDir.xyz: cos(angle) (<= -1: none), smoothstep width

const float PI = 3.14159265359;

vec4 sampleSlot(int i) {
    vec3 uvh = vec3(vUV, 1.0);
    vec2 uv  = vec2(dot(uUvRow0[i], uvh), dot(uUvRow1[i], uvh));
    vec4 v   = texture(tTex[i], vec2(uv.x, 1.0 - uv.y));
    return v * uTexScale[i] + uTexBias[i];
}
float pick(vec4 v, int c) { return c == 1 ? v.y : (c == 2 ? v.z : (c == 3 ? v.w : v.x)); }

mat3 cotangentFrame(vec3 N, vec3 p, vec2 uv) {
    vec3 dp1 = dFdx(p), dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float m = max(dot(T, T), dot(B, B));
    if (m < 1e-20) return mat3(vec3(1,0,0), vec3(0,1,0), N);
    float invmax = inversesqrt(m);
    return mat3(T * invmax, B * invmax, N);
}

float shadowPcf(vec3 N, vec3 L) {
    if (uShadows == 0) return 1.0;
    vec3 p = vLightPos.xyz / vLightPos.w * 0.5 + 0.5;
    if (any(lessThan(p.xy, vec2(0.0))) || any(greaterThan(p.xy, vec2(1.0)))) return 1.0;
    float bias = uShadowTexel * (1.5 + 3.0 * (1.0 - clamp(dot(N, L), 0.0, 1.0)));
    float sum = 0.0;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x)
            sum += texture(tShadow, vec3(p.xy + vec2(x, y) * uShadowTexel, p.z - bias));
    return sum / 25.0;
}

%TONEMAP%
// GGX specular + Lambert diffuse (the sun and the local lights).
vec3 brdf(vec3 N, vec3 V, vec3 L, vec3 base, float rough, float metal) {
    vec3  H   = normalize(L + V);
    float NdL = max(dot(N, L), 0.0);
    float NdV = max(dot(N, V), 1e-3);
    float NdH = max(dot(N, H), 0.0);
    float VdH = max(dot(V, H), 0.0);
    float a2  = rough * rough * rough * rough;
    float d   = NdH * NdH * (a2 - 1.0) + 1.0;
    float D   = a2 / (PI * d * d);
    float k   = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G   = (NdL / (NdL * (1.0 - k) + k)) * (NdV / (NdV * (1.0 - k) + k));
    vec3  F0  = mix(vec3(0.04), base, metal);
    vec3  F   = F0 + (1.0 - F0) * pow(1.0 - VdH, 5.0);
    vec3  spec = D * G * F / max(4.0 * NdL * NdV, 1e-4);
    vec3  diff = (1.0 - metal) * (1.0 - F) * base / PI;
    return diff + spec;
}

void main() {
    vec3 base = uBaseColor;
    float alpha = uOpacity;
    if (uHasTex[0] != 0) base = sampleSlot(0).rgb;
    if (uHasTex[5] != 0) alpha = pick(sampleSlot(5), uChannel[5]);
    if (uAlphaCutoff > 0.0 && alpha < uAlphaCutoff) discard;
    base = clamp(base, 0.0, 1.0);
    float rough = clamp(uHasTex[2] != 0 ? pick(sampleSlot(2), uChannel[2]) : uRoughness, 0.04, 1.0);
    float metal = clamp(uHasTex[3] != 0 ? pick(sampleSlot(3), uChannel[3]) : uMetallic, 0.0, 1.0);
    vec3  emis  = uHasTex[4] != 0 ? sampleSlot(4).rgb : uEmissive;

    vec3 V  = normalize(uCamPos - vWorldPos);
    vec3 Ng = normalize(cross(dFdx(vWorldPos), dFdy(vWorldPos)));
    vec3 N  = uHasNormals != 0 ? normalize(vNormal) : Ng;
    if (dot(N, V) < 0.0) N = -N;                       // two-sided
    if (uHasTex[1] != 0) {
        vec3 nts = sampleSlot(1).xyz;
        if (dot(nts, nts) > 1e-6) N = normalize(cotangentFrame(N, vWorldPos, vUV) * normalize(nts));
    }

    vec3  L   = normalize(uSunDir);
    float NdL = max(dot(N, L), 0.0);
    vec3  F0  = mix(vec3(0.04), base, metal);
    float sh  = NdL > 0.0 ? shadowPcf(N, L) : 0.0;
    vec3  direct = NdL > 0.0 ? brdf(N, V, L, base, rough, metal) * uSunIrradiance * NdL * sh : vec3(0.0);
    for (int i = 0; i < uNumPt; ++i) {
        vec3  l;
        vec3  E;
        if (uPtPos[i].w > 1.5) {
            l = uPtPos[i].xyz;
            E = uPtI[i];
        } else {
            vec3  Lv = uPtPos[i].xyz - vWorldPos;
            float r2 = max(dot(Lv, Lv), 1e-12);
            l = Lv * inversesqrt(r2);
            float emitCos = uPtPos[i].w > 0.5 ? max(dot(-l, uPtDir[i].xyz), 0.0) : 1.0;
            if (uPtSpot[i].x > -1.0) {
                float c = dot(-l, uPtDir[i].xyz);
                emitCos *= uPtSpot[i].y > 0.0 ? smoothstep(0.0, 1.0, (c - uPtSpot[i].x) / uPtSpot[i].y)
                                              : step(uPtSpot[i].x, c);
            }
            E = uPtI[i] * (emitCos / max(r2, uPtDir[i].w));
        }
        float nl = dot(N, l);
        if (nl > 0.0) direct += brdf(N, V, l, base, rough, metal) * E * nl;
    }

    vec3 hemi    = mix(uGroundColor, uSkyColor, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 ambient = base * (1.0 - metal) * hemi + F0 * mix(uGroundColor, uSkyColor, clamp(reflect(-V, N).y * 0.5 + 0.5, 0.0, 1.0)) * (1.0 - rough * 0.7);
    vec3 color = ambient + direct + emis;

    if (uTransmission > 0.0) alpha = clamp(1.0 - 0.85 * uTransmission, 0.08, 1.0);

    fragLum = dot(color, vec3(0.2126, 0.7152, 0.0722));
    color *= uExposure;
    if (uToneMapper == 0) color = acesFitted(color);
    else if (uToneMapper == 1) color = agx(color);
    fragColor = vec4(srgbOetf(color), alpha);
}
)GLSL";

const char* kShadowVS = R"GLSL(
#version 460 core
layout(location = 0) in vec3 aPos;
layout(location = 2) in vec2 aUV;
uniform mat4 uModel;
uniform mat4 uViewProj;
out vec2 vUV;
void main() { vUV = aUV; gl_Position = uViewProj * uModel * vec4(aPos, 1.0); }
)GLSL";

const char* kShadowFS = R"GLSL(
#version 460 core
in vec2 vUV;
uniform sampler2D tTex[6];
uniform int   uHasTex[6];
uniform int   uChannel[6];
uniform vec3  uUvRow0[6];
uniform vec3  uUvRow1[6];
uniform float uAlphaCutoff;
uniform float uOpacity;
float pick(vec4 v, int c) { return c == 1 ? v.y : (c == 2 ? v.z : (c == 3 ? v.w : v.x)); }
void main() {
    if (uAlphaCutoff <= 0.0) return;
    int i = uHasTex[5] != 0 ? 5 : 0;
    vec3 uvh = vec3(vUV, 1.0);
    vec2 uv = vec2(dot(uUvRow0[i], uvh), dot(uUvRow1[i], uvh));
    vec4 t = texture(tTex[i], vec2(uv.x, 1.0 - uv.y));
    float a = uHasTex[5] != 0 ? pick(t, uChannel[5]) : uOpacity;
    if (a < uAlphaCutoff) discard;
}
)GLSL";

// Sky background: the dome's lat-long HDR (same mapping as the path tracer: +Y up,
// u = (atan2(z, x) + pi/2) / 2pi, v = acos(y) / pi from the top) plus the sun disc of
// an angular DistantLight, drawn at the far plane behind the opaque geometry.
const char* kSkyVS = R"GLSL(
#version 460 core
out vec2 vNdc;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    vNdc = p;
    gl_Position = vec4(p, 1.0, 1.0);
}
)GLSL";

const char* kSkyFS = R"GLSL(
#version 460 core
in vec2 vNdc;
layout(location = 0) out vec4  fragColor;
layout(location = 1) out float fragLum;
uniform sampler2D tSky;
uniform mat4  uInvViewProj;
uniform vec3  uCamPos;
uniform mat3  uWorldToLocal;
uniform vec3  uSkyTint;      // 0 when there is no dome or it is hidden from the camera
uniform vec4  uSunDisc;      // direction, cos(half angle)
uniform vec3  uSunRadiance;  // 0 when there is no visible disc
uniform float uExposure;
uniform int   uToneMapper;
const float PI = 3.14159265358979;
%TONEMAP%
void main() {
    vec4 nearP = uInvViewProj * vec4(vNdc, -1.0, 1.0);
    vec3 dir   = normalize(nearP.xyz / nearP.w - uCamPos);
    vec3 l     = normalize(uWorldToLocal * dir);
    float u    = fract((atan(l.z, l.x) + 0.5 * PI) / (2.0 * PI));
    float v    = acos(clamp(l.y, -1.0, 1.0)) / PI;
    vec3 color = textureLod(tSky, vec2(u, v), 0.0).rgb * uSkyTint;
    if (dot(dir, uSunDisc.xyz) >= uSunDisc.w) color += uSunRadiance;
    fragLum = dot(color, vec3(0.2126, 0.7152, 0.0722));
    color *= uExposure;
    if (uToneMapper == 0) color = acesFitted(color);
    else if (uToneMapper == 1) color = agx(color);
    fragColor = vec4(srgbOetf(color), 1.0);
}
)GLSL";

// Substitutes the shared tone-mapping functions into a fragment shader template.
std::string withToneMap(const char* src) {
    std::string s = src;
    const size_t at = s.find("%TONEMAP%");
    if (at != std::string::npos) s.replace(at, 9, kToneMapGLSL);
    return s;
}

const char* kBlitVS = R"GLSL(
#version 460 core
out vec2 vUV;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUV = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

const char* kBlitFS = R"GLSL(
#version 460 core
in vec2 vUV;
uniform sampler2D tImage;
out vec4 fragColor;
void main() { fragColor = vec4(texture(tImage, vUV).rgb, 1.0); }
)GLSL";

GLuint compileShader(GLenum type, const char* src, std::string& err) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[8192];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        err += std::string("GLSL compile error:\n") + log;
        glDeleteShader(s);
        return 0;
    }
    return s;
}

GLuint linkProgram(const char* vs, const char* fs, std::string& err) {
    GLuint v = compileShader(GL_VERTEX_SHADER, vs, err);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs, err);
    if (!v || !f) return 0;
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    glDeleteShader(v);
    glDeleteShader(f);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[8192];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        err += std::string("GLSL link error:\n") + log;
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

GLint loc(GLuint p, const char* name) { return glGetUniformLocation(p, name); }

void setSamplerArray(GLuint p) {
    glUseProgram(p);
    for (int i = 0; i < 6; ++i) {
        const std::string n = "tTex[" + std::to_string(i) + "]";
        glUniform1i(loc(p, n.c_str()), i);
    }
}

GLuint makeSolidTexture(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    GLuint t = 0;
    const uint8_t px[4] = {r, g, b, a};
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 1, 1);
    glTextureSubImage2D(t, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    return t;
}

float lum(const glm::vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

}  // namespace

// ---------------------------------------------------------------------------
void GlRasterizer::MaterialUniforms::query(GLuint p) {
    hasTex       = loc(p, "uHasTex");
    channel      = loc(p, "uChannel");
    uvRow0       = loc(p, "uUvRow0");
    uvRow1       = loc(p, "uUvRow1");
    texScale     = loc(p, "uTexScale");
    texBias      = loc(p, "uTexBias");
    alphaCutoff  = loc(p, "uAlphaCutoff");
    opacity      = loc(p, "uOpacity");
    baseColor    = loc(p, "uBaseColor");
    emissive     = loc(p, "uEmissive");
    metallic     = loc(p, "uMetallic");
    roughness    = loc(p, "uRoughness");
    transmission = loc(p, "uTransmission");
    model        = loc(p, "uModel");
    normalMat    = loc(p, "uNormalMat");
    hasNormals   = loc(p, "uHasNormals");
}

GlRasterizer::~GlRasterizer() { destroy(); }

void GlRasterizer::destroy() {
    if (pboRes_) {
        cudaGraphicsUnregisterResource(pboRes_);
        pboRes_ = nullptr;
    }
    if (pbo_) glDeleteBuffers(1, &pbo_);
    if (dispTex_) glDeleteTextures(1, &dispTex_);
    pbo_ = dispTex_ = 0;
    for (auto& m : meshes_) {
        glDeleteVertexArrays(1, &m.vao);
        glDeleteBuffers(1, &m.vbo);
        glDeleteBuffers(1, &m.ebo);
    }
    meshes_.clear();
    if (!textures_.empty()) glDeleteTextures(GLsizei(textures_.size()), textures_.data());
    textures_.clear();
    for (GLuint* t : {&whiteTex_, &flatNormalTex_, &shadowTex_})
        if (*t) { glDeleteTextures(1, t); *t = 0; }
    if (shadowFbo_) glDeleteFramebuffers(1, &shadowFbo_);
    shadowFbo_ = 0;
    ensureSceneTarget(0, 0);
    if (meterFence_) glDeleteSync(meterFence_);
    meterFence_ = nullptr;
    if (meterPbo_) glDeleteBuffers(1, &meterPbo_);
    meterPbo_ = 0;
    if (skyTex_) glDeleteTextures(1, &skyTex_);
    skyTex_ = 0;
    for (GLuint* p : {&progScene_, &progShadow_, &progBlit_, &progSky_})
        if (*p) { glDeleteProgram(*p); *p = 0; }
    if (blitVao_) glDeleteVertexArrays(1, &blitVao_);
    blitVao_ = 0;
}

bool GlRasterizer::initialize(const Scene& scene, size_t vramBytes, std::string& err) {
    progScene_  = linkProgram(kSceneVS, withToneMap(kSceneFS).c_str(), err);
    progShadow_ = linkProgram(kShadowVS, kShadowFS, err);
    progBlit_   = linkProgram(kBlitVS, kBlitFS, err);
    progSky_    = linkProgram(kSkyVS, withToneMap(kSkyFS).c_str(), err);
    if (!progScene_ || !progShadow_ || !progBlit_ || !progSky_) return false;
    setSamplerArray(progScene_);
    glUniform1i(loc(progScene_, "tShadow"), 6);
    setSamplerArray(progShadow_);
    sceneU_.query(progScene_);
    shadowU_.query(progShadow_);
    glUseProgram(progBlit_);
    glUniform1i(loc(progBlit_, "tImage"), 0);
    glCreateVertexArrays(1, &blitVao_);
    glUseProgram(progSky_);
    glUniform1i(loc(progSky_, "tSky"), 7);
    createSkyTexture(scene);

    whiteTex_      = makeSolidTexture(255, 255, 255, 255);
    flatNormalTex_ = makeSolidTexture(128, 128, 255, 255);

    // Textures from the loader's down-sampled previews.
    textures_.resize(scene.images.size(), 0);
    texChannels_.resize(scene.images.size(), 4);
    for (size_t i = 0; i < scene.images.size(); ++i) {
        const GpuImage& img = *scene.images[i];
        texChannels_[i] = img.gpuChannels;
        if (img.preview.empty()) continue;
        GLuint t = 0;
        const int levels = 1 + int(std::floor(std::log2(float(std::max(img.previewWidth, img.previewHeight)))));
        glCreateTextures(GL_TEXTURE_2D, 1, &t);
        glTextureStorage2D(t, levels, img.srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8, img.previewWidth, img.previewHeight);
        glTextureSubImage2D(t, 0, 0, 0, img.previewWidth, img.previewHeight, GL_RGBA, GL_UNSIGNED_BYTE, img.preview.data());
        glGenerateTextureMipmap(t);
        glTextureParameteri(t, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTextureParameteri(t, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTextureParameteri(t, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTextureParameteri(t, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glTextureParameterf(t, GL_TEXTURE_MAX_ANISOTROPY, 8.0f);
        textures_[i] = t;
        texBytes_ += size_t(img.previewWidth) * img.previewHeight * 4 * 4 / 3;
    }

    // Meshes: interleaved position / normal / uv.
    meshes_.resize(scene.meshes.size());
    for (size_t i = 0; i < scene.meshes.size(); ++i) {
        const Mesh& m = scene.meshes[i];
        std::vector<float> v(m.positions.size() * 8);
        for (size_t k = 0; k < m.positions.size(); ++k) {
            float* d = &v[k * 8];
            d[0] = m.positions[k].x; d[1] = m.positions[k].y; d[2] = m.positions[k].z;
            const glm::vec3 n = m.normals.empty() ? glm::vec3(0, 1, 0) : m.normals[k];
            d[3] = n.x; d[4] = n.y; d[5] = n.z;
            const glm::vec2 uv = m.uvs.empty() ? glm::vec2(0) : m.uvs[k];
            d[6] = uv.x; d[7] = uv.y;
        }
        GlMesh& g = meshes_[i];
        glCreateVertexArrays(1, &g.vao);
        glCreateBuffers(1, &g.vbo);
        glCreateBuffers(1, &g.ebo);
        glNamedBufferStorage(g.vbo, GLsizeiptr(v.size() * sizeof(float)), v.data(), 0);
        glNamedBufferStorage(g.ebo, GLsizeiptr(m.indices.size() * sizeof(uint32_t)), m.indices.data(), 0);
        glVertexArrayVertexBuffer(g.vao, 0, g.vbo, 0, 8 * sizeof(float));
        glVertexArrayElementBuffer(g.vao, g.ebo);
        for (GLuint a = 0; a < 3; ++a) glEnableVertexArrayAttrib(g.vao, a);
        glVertexArrayAttribFormat(g.vao, 0, 3, GL_FLOAT, GL_FALSE, 0);
        glVertexArrayAttribFormat(g.vao, 1, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float));
        glVertexArrayAttribFormat(g.vao, 2, 2, GL_FLOAT, GL_FALSE, 6 * sizeof(float));
        for (GLuint a = 0; a < 3; ++a) glVertexArrayAttribBinding(g.vao, a, 0);
        for (const auto& sm : m.subMeshes) g.hasGlass |= scene.materials[sm.material].isTransmissive();
    }

    createShadowMap(vramBytes > (size_t(12) << 30) ? 4096 : 2048);
    return true;
}

void GlRasterizer::createShadowMap(int size) {
    shadowSize_ = size;
    glCreateTextures(GL_TEXTURE_2D, 1, &shadowTex_);
    glTextureStorage2D(shadowTex_, 1, GL_DEPTH_COMPONENT32F, size, size);
    glTextureParameteri(shadowTex_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(shadowTex_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(shadowTex_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTextureParameteri(shadowTex_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const float border[4] = {1, 1, 1, 1};
    glTextureParameterfv(shadowTex_, GL_TEXTURE_BORDER_COLOR, border);
    glTextureParameteri(shadowTex_, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTextureParameteri(shadowTex_, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    glCreateFramebuffers(1, &shadowFbo_);
    glNamedFramebufferTexture(shadowFbo_, GL_DEPTH_ATTACHMENT, shadowTex_, 0);
    glNamedFramebufferDrawBuffer(shadowFbo_, GL_NONE);
    glNamedFramebufferReadBuffer(shadowFbo_, GL_NONE);
}

void GlRasterizer::updateLighting(const Scene& scene, const RenderSettings& s) {
    const EnvironmentLight& env = scene.env;
    const glm::mat3 userRot = glm::mat3(glm::rotate(glm::mat4(1.0f), glm::radians(s.envRotationDeg), glm::vec3(0, 1, 0)));
    const glm::mat3 l2w = userRot * env.localToWorld;
    const glm::vec3 tint = env.valid ? env.tint() * s.envIntensityScale : glm::vec3(0.0f);

    if (!scene.distantLights.empty()) {
        sunDir_        = glm::normalize(scene.distantLights.front().direction);
        sunIrradiance_ = scene.distantLights.front().irradiance();
    } else if (env.valid && env.sunSolidAngle > 0.0f) {
        sunDir_        = glm::normalize(l2w * env.sunDirLocal);
        sunIrradiance_ = env.sunRadiance * env.sunSolidAngle * tint;
    } else {
        sunDir_        = glm::normalize(env.valid ? l2w * env.sunDirLocal : glm::vec3(0.3f, 0.8f, 0.2f));
        sunIrradiance_ = glm::vec3(lum(env.avgUpper * tint) * 1.5f);
    }
    // Sky background, matching what the path tracer's camera rays see: the dome (unless
    // hidden from the camera) and the disc of an angular DistantLight.
    const bool domeEnabled = env.valid && lum(tint) > 0.0f;
    skyWorldToLocal_ = glm::transpose(l2w);
    skyTint_         = (domeEnabled && s.envVisibleToCamera && skyTex_) ? tint : glm::vec3(0.0f);
    sunDisc_         = glm::vec4(0, 1, 0, 2);
    sunDiscRadiance_ = glm::vec3(0.0f);
    if (!scene.distantLights.empty() && (s.envVisibleToCamera || !domeEnabled)) {
        const DistantLight& L = scene.distantLights.front();
        const float half = glm::radians(std::clamp(L.angleDeg, 0.0f, 20.0f) * 0.5f);
        if (half > 1e-5f) {
            const float cosMax = std::cos(half);
            sunDisc_         = glm::vec4(glm::normalize(L.direction), cosMax);
            sunDiscRadiance_ = L.irradiance() / (2.0f * glm::pi<float>() * (1.0f - cosMax));
        }
    }

    // Preview lights besides the shadowed sun: the brightest local lights and the other
    // distant lights (8 at most, no shadows).  A rect / disk is a one-sided point emitter
    // of intensity L * A * cos; a sphere one of L * pi r^2; a point light stores I itself.
    ptPos_.clear();
    ptDir_.clear();
    ptI_.clear();
    ptSpot_.clear();
    std::vector<const LocalLight*> byPower;
    for (const LocalLight& L : scene.localLights) byPower.push_back(&L);
    std::sort(byPower.begin(), byPower.end(), [](const LocalLight* a, const LocalLight* b) { return a->power() > b->power(); });
    for (size_t i = 1; i < scene.distantLights.size() && ptPos_.size() < 8; ++i) {
        ptPos_.push_back(glm::vec4(glm::normalize(scene.distantLights[i].direction), 2.0f));
        ptDir_.push_back(glm::vec4(0.0f));
        ptI_.push_back(scene.distantLights[i].irradiance() * s.rasterSunScale);
        ptSpot_.push_back(glm::vec2(-2.0f, 0.0f));
    }
    for (const LocalLight* L : byPower) {
        if (ptPos_.size() >= 8) break;
        const bool point  = L->type == LocalLight::Point;
        const bool sphere = L->type == LocalLight::Sphere || point;
        const float projArea = point ? 1.0f : sphere ? glm::pi<float>() * L->radius * L->radius : L->area;
        const float minD2    = point ? 1e-4f : sphere ? L->radius * L->radius : 0.25f * L->area;
        ptPos_.push_back(glm::vec4(L->center, sphere ? 0.0f : 1.0f));
        ptDir_.push_back(glm::vec4(L->normal, minD2));
        ptI_.push_back(L->radiance * projArea);
        glm::vec2 spot(-2.0f, 0.0f);
        if (L->spot) {
            spot.x = std::cos(glm::radians(std::clamp(L->coneAngleDeg, 0.0f, 180.0f)));
            spot.y = (1.0f - spot.x) * L->coneSoftness;
        }
        ptSpot_.push_back(spot);
    }

    if (sunDir_.y < 0.02f) sunIrradiance_ *= std::max(0.0f, sunDir_.y + 0.02f) * 50.0f;  // sun below horizon
    sunIrradiance_ *= s.rasterSunScale;
    // Hemisphere ambient.  Architectural interiors are filled mostly by inter-reflected
    // light rather than by the (blue) sky directly, so the sky term is desaturated and a
    // warm sun-bounce estimate (albedo ~0.5, ~1/3 of the sunlit energy re-scattered) is added.
    const glm::vec3 up = glm::transpose(l2w) * glm::vec3(0, 1, 0);
    const float upness = glm::clamp(up.y, -1.0f, 1.0f) * 0.5f + 0.5f;
    auto desaturate = [](const glm::vec3& c, float k) { return glm::mix(glm::vec3(lum(c)), c, k); };
    const glm::vec3 sky    = desaturate(glm::mix(env.avgLower, env.avgUpper, upness) * tint, 0.35f);
    const glm::vec3 ground = desaturate(glm::mix(env.avgUpper, env.avgLower, upness) * tint, 0.35f);
    const glm::vec3 bounce = sunIrradiance_ * (0.5f / glm::pi<float>()) * 0.22f * glm::vec3(1.0f, 0.93f, 0.85f);
    skyColor_    = (sky * 0.8f + bounce * 0.7f) * s.rasterAmbient;
    groundColor_ = (ground * 0.5f + sky * 0.2f + bounce) * s.rasterAmbient;
    shadowDirty_ = true;
}

GLuint GlRasterizer::texFor(int image) const {
    if (image < 0 || size_t(image) >= textures_.size() || !textures_[size_t(image)]) return 0;
    return textures_[size_t(image)];
}

void GlRasterizer::bindMaterial(const Scene& scene, const Material& m, GLuint p, bool shadowPass) {
    const TextureSlot* slots[6] = {&m.baseColorTex, &m.normalTex, &m.roughnessTex, &m.metallicTex, &m.emissiveTex, &m.opacityTex};
    int has[6], ch[6];
    float row0[18], row1[18], scl[24], bia[24];
    for (int i = 0; i < 6; ++i) {
        const TextureSlot& s = *slots[i];
        const GLuint t = texFor(s.image);
        has[i] = t ? 1 : 0;
        int c = s.channel;
        if (t && texChannels_[size_t(s.image)] == 2 && c == 1) c = 3;  // grey+alpha preview stores alpha in .a
        ch[i] = c;
        glBindTextureUnit(GLuint(i), t ? t : (i == 1 ? flatNormalTex_ : whiteTex_));
        row0[i * 3 + 0] = s.uvRow0.x; row0[i * 3 + 1] = s.uvRow0.y; row0[i * 3 + 2] = s.uvRow0.z;
        row1[i * 3 + 0] = s.uvRow1.x; row1[i * 3 + 1] = s.uvRow1.y; row1[i * 3 + 2] = s.uvRow1.z;
        // HDR textures: the 8-bit preview holds value / previewScale.
        const float ps = t ? scene.images[size_t(s.image)]->previewScale : 1.0f;
        for (int k = 0; k < 4; ++k) { scl[i * 4 + k] = s.scale[k] * ps; bia[i * 4 + k] = s.bias[k]; }
    }
    const MaterialUniforms& u = uniformsFor(p);
    glUniform1iv(u.hasTex, 6, has);
    glUniform1iv(u.channel, 6, ch);
    glUniform3fv(u.uvRow0, 6, row0);
    glUniform3fv(u.uvRow1, 6, row1);
    // Stochastic alpha (path tracer) is shown as a 0.5 cut-out in the fast preview.
    glUniform1f(u.alphaCutoff, m.alphaCutout ? m.opacityThreshold : (m.alphaStochastic ? 0.5f : 0.0f));
    glUniform1f(u.opacity, m.opacity);
    if (shadowPass) return;
    glUniform4fv(u.texScale, 6, scl);
    glUniform4fv(u.texBias, 6, bia);
    glUniform3fv(u.baseColor, 1, glm::value_ptr(m.baseColor));
    glUniform3fv(u.emissive, 1, glm::value_ptr(m.emissive));
    glUniform1f(u.metallic, m.metallic);
    glUniform1f(u.roughness, m.roughness);
    glUniform1f(u.transmission, m.isTransmissive() ? m.transmission : 0.0f);
    (void)scene;
}

void GlRasterizer::drawInstances(const Scene& scene, GLuint p, bool shadowPass, bool glassPass, const glm::mat4& viewProj) {
    const MaterialUniforms& u = uniformsFor(p);
    const GLint locModel  = u.model;
    const GLint locNormal = u.normalMat;
    const GLint locHasN   = u.hasNormals;
    // Frustum planes (Gribb/Hartmann) for per-instance AABB culling.
    glm::vec4 planes[6];
    const glm::mat4 t = glm::transpose(viewProj);
    planes[0] = t[3] + t[0]; planes[1] = t[3] - t[0];
    planes[2] = t[3] + t[1]; planes[3] = t[3] - t[1];
    planes[4] = t[3] + t[2]; planes[5] = t[3] - t[2];

    for (const Instance& inst : scene.instances) {
        const Mesh& m = scene.meshes[inst.mesh];
        const GlMesh& g = meshes_[inst.mesh];
        if (glassPass && !g.hasGlass) continue;
        // Cull with the world-space bounding sphere.
        const glm::vec3 c = glm::vec3(inst.transform * glm::vec4(0.5f * (m.bmin + m.bmax), 1.0f));
        const float sx = glm::length(glm::vec3(inst.transform[0])), sy = glm::length(glm::vec3(inst.transform[1])),
                    sz = glm::length(glm::vec3(inst.transform[2]));
        const float r = 0.5f * glm::length(m.bmax - m.bmin) * std::max(sx, std::max(sy, sz));
        bool visible = true;
        for (const auto& pl : planes) {
            if (glm::dot(glm::vec3(pl), c) + pl.w < -r * glm::length(glm::vec3(pl))) { visible = false; break; }
        }
        if (!visible) continue;

        glUniformMatrix4fv(locModel, 1, GL_FALSE, glm::value_ptr(inst.transform));
        if (!shadowPass) {
            const glm::mat3 nm = glm::inverseTranspose(glm::mat3(inst.transform));
            glUniformMatrix3fv(locNormal, 1, GL_FALSE, glm::value_ptr(nm));
            glUniform1i(locHasN, m.normals.empty() ? 0 : 1);
        }
        glBindVertexArray(g.vao);
        for (const SubMesh& sm : m.subMeshes) {
            const Material& mat = scene.materials[sm.material];
            if (shadowPass && mat.thinTransmissive) continue;  // panes let the sun in (solid pieces cast a shadow, as in the path tracer)
            if (!shadowPass && (mat.isTransmissive() != glassPass)) continue;
            bindMaterial(scene, mat, p, shadowPass);
            glDrawElements(GL_TRIANGLES, GLsizei(sm.indexCount), GL_UNSIGNED_INT,
                           reinterpret_cast<const void*>(uintptr_t(sm.firstIndex) * sizeof(uint32_t)));
            ++drawCalls_;
        }
    }
}

void GlRasterizer::renderShadowPass(const Scene& scene) {
    const glm::vec3 c = scene.center();
    const float     r = std::max(scene.radius(), 1e-3f);
    const glm::vec3 L = glm::normalize(sunDir_);
    const glm::vec3 up = std::abs(L.y) > 0.99f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
    const glm::mat4 view = glm::lookAt(c + L * (2.0f * r), c, up);
    const glm::mat4 proj = glm::ortho(-r, r, -r, r, 0.01f * r, 4.0f * r);
    lightViewProj_ = proj * view;

    glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo_);
    glViewport(0, 0, shadowSize_, shadowSize_);
    glClear(GL_DEPTH_BUFFER_BIT);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(1.5f, 2.0f);
    glUseProgram(progShadow_);
    glUniformMatrix4fv(loc(progShadow_, "uViewProj"), 1, GL_FALSE, glm::value_ptr(lightViewProj_));
    drawInstances(scene, progShadow_, true, false, lightViewProj_);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    shadowDirty_ = false;
}

void GlRasterizer::renderScene(const Scene& scene, const Camera& cam, const RenderSettings& s, int vpW, int vpH,
                               bool meter) {
    drawCalls_ = 0;
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);

    if (s.rasterShadows && shadowDirty_) renderShadowPass(scene);

    ensureSceneTarget(vpW, vpH);
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo_);
    glViewport(0, 0, vpW, vpH);
    // Everything not covered by geometry is drawn by the sky pass below.
    const float clearColor[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    const float clearLum[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    const float clearDepth    = 1.0f;
    glClearNamedFramebufferfv(sceneFbo_, GL_COLOR, 0, clearColor);
    glClearNamedFramebufferfv(sceneFbo_, GL_COLOR, 1, clearLum);
    glClearNamedFramebufferfv(sceneFbo_, GL_DEPTH, 0, &clearDepth);

    const float aspect = float(vpW) / float(std::max(vpH, 1));
    const glm::mat4 viewProj = cam.projMatrix(aspect) * cam.viewMatrix();
    glUseProgram(progScene_);
    glUniformMatrix4fv(loc(progScene_, "uViewProj"), 1, GL_FALSE, glm::value_ptr(viewProj));
    glUniformMatrix4fv(loc(progScene_, "uLightViewProj"), 1, GL_FALSE, glm::value_ptr(lightViewProj_));
    glUniform3fv(loc(progScene_, "uCamPos"), 1, glm::value_ptr(cam.position));
    glUniform3fv(loc(progScene_, "uSunDir"), 1, glm::value_ptr(sunDir_));
    glUniform3fv(loc(progScene_, "uSunIrradiance"), 1, glm::value_ptr(sunIrradiance_));
    glUniform3fv(loc(progScene_, "uSkyColor"), 1, glm::value_ptr(skyColor_));
    glUniform3fv(loc(progScene_, "uGroundColor"), 1, glm::value_ptr(groundColor_));
    glUniform1i(loc(progScene_, "uShadows"), s.rasterShadows ? 1 : 0);
    glUniform1f(loc(progScene_, "uExposure"), std::exp2(s.exposureEV));
    glUniform1i(loc(progScene_, "uToneMapper"), int(s.toneMapper));
    glUniform1f(loc(progScene_, "uShadowTexel"), 1.0f / float(shadowSize_));
    glUniform1i(loc(progScene_, "uNumPt"), int(ptPos_.size()));
    if (!ptPos_.empty()) {
        glUniform4fv(loc(progScene_, "uPtPos"), GLsizei(ptPos_.size()), glm::value_ptr(ptPos_[0]));
        glUniform4fv(loc(progScene_, "uPtDir"), GLsizei(ptDir_.size()), glm::value_ptr(ptDir_[0]));
        glUniform3fv(loc(progScene_, "uPtI"), GLsizei(ptI_.size()), glm::value_ptr(ptI_[0]));
        glUniform2fv(loc(progScene_, "uPtSpot"), GLsizei(ptSpot_.size()), glm::value_ptr(ptSpot_[0]));
    }
    glBindTextureUnit(6, shadowTex_);

    drawInstances(scene, progScene_, false, false, viewProj);

    // Sky at the far plane, only where no opaque geometry was drawn (before the glass,
    // so the window panes blend over it).
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_FALSE);
    glUseProgram(progSky_);
    const glm::mat4 invViewProj = glm::inverse(viewProj);
    glUniformMatrix4fv(loc(progSky_, "uInvViewProj"), 1, GL_FALSE, glm::value_ptr(invViewProj));
    glUniform3fv(loc(progSky_, "uCamPos"), 1, glm::value_ptr(cam.position));
    glUniformMatrix3fv(loc(progSky_, "uWorldToLocal"), 1, GL_FALSE, glm::value_ptr(skyWorldToLocal_));
    glUniform3fv(loc(progSky_, "uSkyTint"), 1, glm::value_ptr(skyTint_));
    glUniform4fv(loc(progSky_, "uSunDisc"), 1, glm::value_ptr(sunDisc_));
    glUniform3fv(loc(progSky_, "uSunRadiance"), 1, glm::value_ptr(sunDiscRadiance_));
    glUniform1f(loc(progSky_, "uExposure"), std::exp2(s.exposureEV));
    glUniform1i(loc(progSky_, "uToneMapper"), int(s.toneMapper));
    glBindTextureUnit(7, skyTex_ ? skyTex_ : whiteTex_);
    glBindVertexArray(blitVao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glUseProgram(progScene_);

    // Thin glass: blended, no depth writes.  The meter looks through it (luminance not written).
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    drawInstances(scene, progScene_, false, true, viewProj);
    glColorMaski(1, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glBindVertexArray(0);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBlitNamedFramebuffer(sceneFbo_, 0, 0, 0, vpW, vpH, 0, 0, vpW, vpH, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    // Auto-exposure: box-filter the luminance down to ~64 cells across (mean linear
    // luminance per cell) and read that level back without stalling (fence + PBO).
    if (meter && !meterFence_) {
        glGenerateTextureMipmap(sceneLum_);
        meterW_ = std::max(1, sceneW_ >> meterLevel_);
        meterH_ = std::max(1, sceneH_ >> meterLevel_);
        const GLsizeiptr bytes = GLsizeiptr(meterW_) * meterH_ * sizeof(float);
        if (!meterPbo_) glCreateBuffers(1, &meterPbo_);
        glNamedBufferData(meterPbo_, bytes, nullptr, GL_STREAM_READ);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, meterPbo_);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glGetTextureImage(sceneLum_, meterLevel_, GL_RED, GL_FLOAT, GLsizei(bytes), nullptr);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        meterFence_ = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    }
}

bool GlRasterizer::fetchMeter(std::vector<float>& cells, int& gw, int& gh, bool wait) {
    if (!meterFence_) return false;
    const GLenum r = wait ? glClientWaitSync(meterFence_, GL_SYNC_FLUSH_COMMANDS_BIT, GLuint64(1000000000))
                          : glClientWaitSync(meterFence_, 0, 0);
    if (r != GL_ALREADY_SIGNALED && r != GL_CONDITION_SATISFIED) return false;
    glDeleteSync(meterFence_);
    meterFence_ = nullptr;
    gw = meterW_;
    gh = meterH_;
    cells.resize(size_t(gw) * gh);
    glGetNamedBufferSubData(meterPbo_, 0, GLsizeiptr(cells.size() * sizeof(float)), cells.data());
    return true;
}

// Sky background texture: the dome HDR resampled on the GPU (box filter) to at most
// 2048 x 1024, clamped to the half-float range.
void GlRasterizer::createSkyTexture(const Scene& scene) {
    const EnvironmentLight& env = scene.env;
    if (!env.valid || !env.image || !env.image->tex || env.image->gpuChannels != 4) return;
    const int w = std::min(2048, env.image->width), h = std::max(1, w / 2);
    float4* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, size_t(w) * h * sizeof(float4)));
    launchResampleLatLong(env.image->tex, d, w, h, nullptr);
    std::vector<float> px(size_t(w) * h * 4);
    CUDA_CHECK(cudaMemcpy(px.data(), d, px.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d));
    for (float& v : px) v = std::isfinite(v) ? std::clamp(v, 0.0f, 65000.0f) : 0.0f;
    glCreateTextures(GL_TEXTURE_2D, 1, &skyTex_);
    glTextureStorage2D(skyTex_, 1, GL_RGBA16F, w, h);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTextureSubImage2D(skyTex_, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, px.data());
    glTextureParameteri(skyTex_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(skyTex_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(skyTex_, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(skyTex_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    texBytes_ += size_t(w) * h * 8;
}

// Offscreen scene target; (0, 0) frees it.
void GlRasterizer::ensureSceneTarget(int width, int height) {
    if (width == sceneW_ && height == sceneH_ && (sceneFbo_ || width == 0)) return;
    if (sceneFbo_) glDeleteFramebuffers(1, &sceneFbo_);
    for (GLuint* t : {&sceneColor_, &sceneLum_, &sceneDepth_})
        if (*t) { glDeleteTextures(1, t); *t = 0; }
    sceneFbo_ = 0;
    sceneW_ = width;
    sceneH_ = height;
    if (width <= 0 || height <= 0) return;
    // Meter level: the first mip at most kMeterCellsAcross (64) texels wide.
    meterLevel_ = 0;
    while ((width >> meterLevel_) > kMeterCellsAcross) ++meterLevel_;
    glCreateTextures(GL_TEXTURE_2D, 1, &sceneColor_);
    glTextureStorage2D(sceneColor_, 1, GL_RGBA8, width, height);
    glCreateTextures(GL_TEXTURE_2D, 1, &sceneLum_);
    glTextureStorage2D(sceneLum_, meterLevel_ + 1, GL_R32F, width, height);
    glTextureParameteri(sceneLum_, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_NEAREST);
    glCreateTextures(GL_TEXTURE_2D, 1, &sceneDepth_);
    glTextureStorage2D(sceneDepth_, 1, GL_DEPTH_COMPONENT24, width, height);
    glCreateFramebuffers(1, &sceneFbo_);
    glNamedFramebufferTexture(sceneFbo_, GL_COLOR_ATTACHMENT0, sceneColor_, 0);
    glNamedFramebufferTexture(sceneFbo_, GL_COLOR_ATTACHMENT1, sceneLum_, 0);
    glNamedFramebufferTexture(sceneFbo_, GL_DEPTH_ATTACHMENT, sceneDepth_, 0);
    const GLenum bufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glNamedFramebufferDrawBuffers(sceneFbo_, 2, bufs);
    glNamedFramebufferReadBuffer(sceneFbo_, GL_COLOR_ATTACHMENT0);
    if (glCheckNamedFramebufferStatus(sceneFbo_, GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        std::fprintf(stderr, "GlRasterizer: scene framebuffer incomplete (%dx%d)\n", width, height);
}

// ---------------------------------------------------------------------------
void GlRasterizer::resizeDisplay(int width, int height) {
    if (width == dispW_ && height == dispH_ && pbo_) return;
    if (pboRes_) {
        CUDA_CHECK(cudaGraphicsUnregisterResource(pboRes_));
        pboRes_ = nullptr;
    }
    if (pbo_) glDeleteBuffers(1, &pbo_);
    if (dispTex_) glDeleteTextures(1, &dispTex_);
    dispW_ = width;
    dispH_ = height;
    glCreateBuffers(1, &pbo_);
    glNamedBufferData(pbo_, GLsizeiptr(size_t(width) * height * 4), nullptr, GL_STREAM_DRAW);
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&pboRes_, pbo_, cudaGraphicsRegisterFlagsWriteDiscard));

    glCreateTextures(GL_TEXTURE_2D, 1, &dispTex_);
    glTextureStorage2D(dispTex_, 1, GL_RGBA8, width, height);
    glTextureParameteri(dispTex_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(dispTex_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(dispTex_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(dispTex_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

uchar4* GlRasterizer::mapPbo(cudaStream_t stream) {
    CUDA_CHECK(cudaGraphicsMapResources(1, &pboRes_, stream));
    void*  ptr  = nullptr;
    size_t size = 0;
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&ptr, &size, pboRes_));
    return static_cast<uchar4*>(ptr);
}

void GlRasterizer::unmapPbo(cudaStream_t stream) {
    CUDA_CHECK(cudaGraphicsUnmapResources(1, &pboRes_, stream));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTextureSubImage2D(dispTex_, 0, 0, 0, dispW_, dispH_, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
}

void GlRasterizer::blitDisplay(int vpW, int vpH) {
    glViewport(0, 0, vpW, vpH);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glUseProgram(progBlit_);
    glBindTextureUnit(0, dispTex_);
    glBindVertexArray(blitVao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);
}

void GlRasterizer::readBackbuffer(int width, int height, std::vector<uint8_t>& rgba) const {
    rgba.resize(size_t(width) * height * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
}

}  // namespace gpt
