#include "render/OptixRenderer.h"

#include "core/AutoExposure.h"
#include "core/OptixCheck.h"
#include "render/PostProcess.h"

#include <optix_function_table_definition.h>  // exactly one translation unit
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

// Embedded by CMake (cmake/EmbedBinary.cmake)
extern const unsigned char g_pathTracerOptixIr[];
extern const std::size_t   g_pathTracerOptixIrSize;
extern const unsigned char g_pathTracerPtx[];
extern const std::size_t   g_pathTracerPtxSize;

namespace gpt {

// ---------------------------------------------------------------------------
void DeviceBuffer::alloc(size_t n) {
    if (n == bytes && ptr) return;
    free();
    if (n == 0) return;
    CUDA_CHECK(cudaMalloc(&ptr, n));
    bytes = n;
}
void DeviceBuffer::free() {
    if (ptr) cudaFree(ptr);
    ptr   = nullptr;
    bytes = 0;
}
void DeviceBuffer::upload(const void* src, size_t n) {
    alloc(n);
    if (n) CUDA_CHECK(cudaMemcpy(ptr, src, n, cudaMemcpyHostToDevice));
}

namespace {

template <typename T>
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct EmptyData { int unused; };
using EmptyRecord = SbtRecord<EmptyData>;

void optixLog(unsigned int level, const char* tag, const char* message, void*) {
    std::fprintf(level <= 2 ? stderr : stdout, "[OptiX][%u][%s] %s\n", level, tag, message);
}

float3 toF3(const glm::vec3& v) { return make_float3(v.x, v.y, v.z); }
float4 toF4(const glm::vec4& v) { return make_float4(v.x, v.y, v.z, v.w); }

void rowsFromMat4(const glm::mat4& m, float4 rows[3]) {
    for (int r = 0; r < 3; ++r) rows[r] = make_float4(m[0][r], m[1][r], m[2][r], m[3][r]);
}
void rowsFromMat3(const glm::mat3& m, float4 rows[3]) {
    for (int r = 0; r < 3; ++r) rows[r] = make_float4(m[0][r], m[1][r], m[2][r], 0.0f);
}

GpuTexRef toTexRef(const TextureSlot& s) {
    GpuTexRef r;
    r.tex     = s.image;
    r.channel = s.channel;
    r.scale   = toF4(s.scale);
    r.bias    = toF4(s.bias);
    r.uv0     = make_float4(s.uvRow0.x, s.uvRow0.y, s.uvRow0.z, 0.0f);
    r.uv1     = make_float4(s.uvRow1.x, s.uvRow1.y, s.uvRow1.z, 0.0f);
    return r;
}

GpuMaterial toGpuMaterial(const Material& m) {
    GpuMaterial g{};
    g.baseColor          = toF3(m.baseColor);
    g.opacity            = m.opacity;
    g.emissive           = toF3(m.emissive);
    g.metallic           = m.metallic;
    g.roughness          = m.roughness;
    g.ior                = m.ior;
    g.opacityThreshold   = m.opacityThreshold;
    g.transmission       = m.transmission;
    g.clearcoat          = m.clearcoat;
    g.clearcoatRoughness = m.clearcoatRoughness;
    g.flags = (m.thinTransmissive ? MAT_THIN_TRANSMISSION : 0u) | (m.solidTransmissive ? MAT_SOLID_TRANSMISSION : 0u) |
              (m.alphaCutout ? MAT_ALPHA_CUTOUT : 0u) | (m.alphaStochastic ? MAT_ALPHA_STOCHASTIC : 0u) |
              (m.isEmissive() ? MAT_EMISSIVE : 0u) | (m.needsAnyHit() ? MAT_NEEDS_ANYHIT : 0u) |
              (m.closedSheet ? MAT_CLOSED_SHEET : 0u);
    g.baseColorTex = toTexRef(m.baseColorTex);
    g.emissiveTex  = toTexRef(m.emissiveTex);
    g.metallicTex  = toTexRef(m.metallicTex);
    g.roughnessTex = toTexRef(m.roughnessTex);
    g.opacityTex   = toTexRef(m.opacityTex);
    g.normalTex    = toTexRef(m.normalTex);
    g.clearcoatTex = toTexRef(m.clearcoatTex);
    return g;
}

float lum(const glm::vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

// Highest PTX ISA the installed driver's JIT understands (CUDA 13.x -> 9.x, 12.x -> 8.x).
void driverPtxIsa(int& isaMajor, int& isaMinor, int& cudaMajor, int& cudaMinor) {
    int drv = 0;
    cudaDriverGetVersion(&drv);
    cudaMajor = drv / 1000;
    cudaMinor = (drv % 1000) / 10;
    if (cudaMajor >= 13) {
        isaMajor = 9;
        isaMinor = cudaMinor;
    } else if (cudaMajor == 12) {
        static const int k12[] = {0, 1, 2, 3, 4, 5, 5, 5, 7, 8};
        isaMajor = 8;
        isaMinor = k12[std::min(cudaMinor, 9)];
    } else {
        isaMajor = 7;
        isaMinor = 8;
    }
}

// The embedded PTX with its '.version' lowered to the driver's ISA when the toolkit is newer.
std::string driverCompatiblePtx() {
    std::string ptx(reinterpret_cast<const char*>(g_pathTracerPtx), g_pathTracerPtxSize);
    int isaMaj = 0, isaMin = 0, cuMaj = 0, cuMin = 0;
    driverPtxIsa(isaMaj, isaMin, cuMaj, cuMin);
    const size_t pos = ptx.find(".version ");
    if (pos == std::string::npos) return ptx;
    const size_t end = ptx.find('\n', pos);
    int maj = 0, min = 0;
    if (std::sscanf(ptx.c_str() + pos, ".version %d.%d", &maj, &min) != 2) return ptx;
    if (maj > isaMaj || (maj == isaMaj && min > isaMin)) {
        std::printf("[OptiX] driver supports CUDA %d.%d (PTX ISA %d.%d); embedded PTX is ISA %d.%d -> lowering header.\n"
                    "        Update the NVIDIA driver to match the CUDA toolkit for best results.\n",
                    cuMaj, cuMin, isaMaj, isaMin, maj, min);
        ptx.replace(pos, end - pos, ".version " + std::to_string(isaMaj) + "." + std::to_string(isaMin));
    }
    return ptx;
}

}  // namespace

// ---------------------------------------------------------------------------
OptixRenderer::OptixRenderer() = default;

OptixRenderer::~OptixRenderer() {
    freeScene();
    freeFrame();
    denoiser_.destroy();
    if (pipeline_) optixPipelineDestroy(pipeline_);
    for (auto* pg : {raygenPG_, missPG_[0], missPG_[1], hitPG_[0], hitPG_[1]})
        if (pg) optixProgramGroupDestroy(pg);
    if (module_) optixModuleDestroy(module_);
    if (context_) optixDeviceContextDestroy(context_);
    if (evStart_) cudaEventDestroy(evStart_);
    if (evStop_) cudaEventDestroy(evStop_);
    if (stream_) cudaStreamDestroy(stream_);
}

void OptixRenderer::initialize() {
    CUDA_CHECK(cudaFree(nullptr));  // make sure the primary context exists
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&evStart_));
    CUDA_CHECK(cudaEventCreate(&evStop_));

    OPTIX_CHECK(optixInit());
    OptixDeviceContextOptions opts{};
    opts.logCallbackFunction = &optixLog;
    opts.logCallbackLevel    = 3;
    OPTIX_CHECK(optixDeviceContextCreate(nullptr, &opts, &context_));

    createModuleAndPipeline();
    buildSbt();
    denoiser_.create(context_);
    launchParams_.alloc(sizeof(LaunchParams));
    rayTotal_.alloc(sizeof(unsigned long long));
}

void OptixRenderer::createModuleAndPipeline() {
    OptixModuleCompileOptions mco{};
    mco.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mco.optLevel         = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mco.debugLevel       = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    OptixPipelineCompileOptions pco{};
    pco.usesMotionBlur                   = 0;
    pco.traversableGraphFlags            = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pco.numPayloadValues                 = 5;
    pco.numAttributeValues               = 2;
    pco.exceptionFlags                   = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags           = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    {
        char   log[4096];
        size_t logSize = sizeof(log);
        OptixResult r = optixModuleCreate(context_, &mco, &pco, reinterpret_cast<const char*>(g_pathTracerOptixIr),
                                          g_pathTracerOptixIrSize, log, &logSize, &module_);
        if (r == OPTIX_SUCCESS) {
            std::printf("[OptiX] device programs loaded from OptiX-IR (%zu KB)\n", g_pathTracerOptixIrSize / 1024);
        } else {
            std::printf("[OptiX] OptiX-IR rejected by the driver (%s) - retrying with PTX\n", optixGetErrorName(r));
            const std::string ptx = driverCompatiblePtx();
            logSize = sizeof(log);
            r = optixModuleCreate(context_, &mco, &pco, ptx.c_str(), ptx.size(), log, &logSize, &module_);
            if (r != OPTIX_SUCCESS)
                throwOptixError(r, (std::string("optixModuleCreate (PTX fallback) - the NVIDIA driver is too old for "
                                                "this CUDA toolkit; please update it.\nLog:\n") + log).c_str(),
                                __FILE__, __LINE__);
            std::printf("[OptiX] device programs loaded from PTX (%zu KB)\n", ptx.size() / 1024);
        }
    }

    OptixProgramGroupOptions pgo{};
    {
        OptixProgramGroupDesc d{};
        d.kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        d.raygen.module            = module_;
        d.raygen.entryFunctionName = "__raygen__pinhole";
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &d, 1, &pgo, log, &sizeof_log, &raygenPG_));
    }
    const char* missNames[RAY_TYPE_COUNT] = {"__miss__radiance", "__miss__shadow"};
    for (int i = 0; i < RAY_TYPE_COUNT; ++i) {
        OptixProgramGroupDesc d{};
        d.kind                   = OPTIX_PROGRAM_GROUP_KIND_MISS;
        d.miss.module            = module_;
        d.miss.entryFunctionName = missNames[i];
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &d, 1, &pgo, log, &sizeof_log, &missPG_[i]));
    }
    {
        OptixProgramGroupDesc d{};
        d.kind                         = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        d.hitgroup.moduleCH            = module_;
        d.hitgroup.entryFunctionNameCH = "__closesthit__radiance";
        d.hitgroup.moduleAH            = module_;
        d.hitgroup.entryFunctionNameAH = "__anyhit__radiance";
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &d, 1, &pgo, log, &sizeof_log, &hitPG_[RAY_TYPE_RADIANCE]));
    }
    {
        OptixProgramGroupDesc d{};
        d.kind                         = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        d.hitgroup.moduleAH            = module_;
        d.hitgroup.entryFunctionNameAH = "__anyhit__shadow";
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &d, 1, &pgo, log, &sizeof_log, &hitPG_[RAY_TYPE_SHADOW]));
    }

    OptixProgramGroup groups[] = {raygenPG_, missPG_[0], missPG_[1], hitPG_[0], hitPG_[1]};
    OptixPipelineLinkOptions plo{};
    plo.maxTraceDepth = 1;  // shading in raygen: no recursive traces
    OPTIX_CHECK_LOG(optixPipelineCreate(context_, &pco, &plo, groups, uint32_t(std::size(groups)), log, &sizeof_log,
                                        &pipeline_));

    OptixStackSizes ss{};
    for (OptixProgramGroup g : groups) OPTIX_CHECK(optixUtilAccumulateStackSizes(g, &ss, pipeline_));
    uint32_t dcTrav = 0, dcState = 0, cont = 0;
    OPTIX_CHECK(optixUtilComputeStackSizes(&ss, 1, 0, 0, &dcTrav, &dcState, &cont));
    OPTIX_CHECK(optixPipelineSetStackSize(pipeline_, dcTrav, dcState, cont, 2 /* IAS -> GAS */));
}

void OptixRenderer::buildSbt() {
    EmptyRecord rg{};
    OPTIX_CHECK(optixSbtRecordPackHeader(raygenPG_, &rg));
    raygenRecord_.upload(&rg, sizeof(rg));

    EmptyRecord ms[RAY_TYPE_COUNT]{};
    for (int i = 0; i < RAY_TYPE_COUNT; ++i) OPTIX_CHECK(optixSbtRecordPackHeader(missPG_[i], &ms[i]));
    missRecords_.upload(ms, sizeof(ms));

    // One hit record per ray type; all geometry shares it (shading data comes from LaunchParams).
    EmptyRecord hg[RAY_TYPE_COUNT]{};
    for (int i = 0; i < RAY_TYPE_COUNT; ++i) OPTIX_CHECK(optixSbtRecordPackHeader(hitPG_[i], &hg[i]));
    hitRecords_.upload(hg, sizeof(hg));

    sbt_                             = {};
    sbt_.raygenRecord                = raygenRecord_.dptr();
    sbt_.missRecordBase              = missRecords_.dptr();
    sbt_.missRecordStrideInBytes     = sizeof(EmptyRecord);
    sbt_.missRecordCount             = RAY_TYPE_COUNT;
    sbt_.hitgroupRecordBase          = hitRecords_.dptr();
    sbt_.hitgroupRecordStrideInBytes = sizeof(EmptyRecord);
    sbt_.hitgroupRecordCount         = RAY_TYPE_COUNT;
}

// ---------------------------------------------------------------------------
void OptixRenderer::freeScene() {
    gasBuffers_.clear();
    gasHandles_.clear();
    for (DeviceBuffer* b : {&iasBuffer_, &instanceBuffer_, &positions_, &normals_, &uvs_, &indices_, &triMaterial_,
                            &triLightLocal_, &meshes_, &instances_, &materials_, &textures_, &triLights_, &triLightCdf_})
        b->free();
    tlas_ = 0;
    numTriLights_ = 0;
    mem_ = OptixMemoryStats{};
}

void OptixRenderer::buildScene(const Scene& scene, LoadProgress* progress) {
    const auto t0 = std::chrono::steady_clock::now();
    freeScene();

    // ---- Materials & textures ---------------------------------------------------
    std::vector<GpuMaterial> mats;
    mats.reserve(scene.materials.size());
    for (const auto& m : scene.materials) mats.push_back(toGpuMaterial(m));
    materials_.upload(mats);
    std::vector<cudaTextureObject_t> texObjs;
    for (const auto& img : scene.images) texObjs.push_back(img->tex);
    if (texObjs.empty()) texObjs.push_back(0);
    textures_.upload(texObjs);
    mem_.materialBytes = materials_.bytes + textures_.bytes;

    // ---- Concatenated geometry ------------------------------------------------------
    struct Offs { size_t v, t; int32_t emissiveCount; };
    std::vector<Offs> offs(scene.meshes.size());
    size_t totalV = 0, totalT = 0;
    for (size_t i = 0; i < scene.meshes.size(); ++i) {
        offs[i] = {totalV, totalT, 0};
        totalV += scene.meshes[i].positions.size();
        totalT += scene.meshes[i].triangleCount();
    }
    std::vector<float3>   pos(totalV), nrm(totalV, make_float3(0, 0, 1));
    std::vector<float2>   uv(totalV, make_float2(0, 0));
    std::vector<uint3>    idx(totalT);
    std::vector<uint32_t> triMat(totalT);
    std::vector<int32_t>  triLight(totalT, -1);
    std::vector<uint32_t> geomFlags(scene.meshes.size());
    for (size_t i = 0; i < scene.meshes.size(); ++i) {
        const Mesh& m = scene.meshes[i];
        const Offs& o = offs[i];
        for (size_t v = 0; v < m.positions.size(); ++v) {
            pos[o.v + v] = toF3(m.positions[v]);
            if (!m.normals.empty()) nrm[o.v + v] = toF3(m.normals[v]);
            if (!m.uvs.empty()) uv[o.v + v] = make_float2(m.uvs[v].x, m.uvs[v].y);
        }
        bool anyHit = false;
        int32_t emissive = 0;
        for (uint32_t t = 0; t < m.triangleCount(); ++t) {
            idx[o.t + t]    = make_uint3(m.indices[t * 3], m.indices[t * 3 + 1], m.indices[t * 3 + 2]);
            triMat[o.t + t] = m.triMaterial[t];
            const Material& mat = scene.materials[m.triMaterial[t]];
            anyHit |= mat.needsAnyHit();
            if (mat.isEmissive()) triLight[o.t + t] = emissive++;
        }
        offs[i].emissiveCount = emissive;
        geomFlags[i] = anyHit ? OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL : OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    }
    positions_.upload(pos);
    normals_.upload(nrm);
    uvs_.upload(uv);
    indices_.upload(idx);
    triMaterial_.upload(triMat);
    triLightLocal_.upload(triLight);
    mem_.geometryBytes = positions_.bytes + normals_.bytes + uvs_.bytes + indices_.bytes + triMaterial_.bytes + triLightLocal_.bytes;

    std::vector<GpuMesh> gmeshes(scene.meshes.size());
    for (size_t i = 0; i < scene.meshes.size(); ++i) {
        const Mesh& m = scene.meshes[i];
        GpuMesh&    g = gmeshes[i];
        g.positions     = positions_.as<float3>() + offs[i].v;
        g.normals       = m.normals.empty() ? nullptr : normals_.as<float3>() + offs[i].v;
        g.uvs           = m.uvs.empty() ? nullptr : uvs_.as<float2>() + offs[i].v;
        g.indices       = indices_.as<uint3>() + offs[i].t;
        g.triMaterial   = triMaterial_.as<uint32_t>() + offs[i].t;
        g.triLightLocal = offs[i].emissiveCount > 0 ? triLightLocal_.as<int32_t>() + offs[i].t : nullptr;
        g.numTriangles  = m.triangleCount();
        g.flags         = (m.normals.empty() ? 0u : MESH_HAS_NORMALS) | (m.uvs.empty() ? 0u : MESH_HAS_UVS);
    }
    meshes_.upload(gmeshes);

    // ---- Instances + emissive triangle lights ------------------------------------
    std::vector<GpuInstance> ginst(scene.instances.size());
    std::vector<GpuTriLight> lights;
    std::vector<float>       power;
    for (size_t i = 0; i < scene.instances.size(); ++i) {
        const Instance& inst = scene.instances[i];
        GpuInstance& g = ginst[i];
        rowsFromMat4(inst.transform, g.objectToWorld);
        rowsFromMat3(glm::inverseTranspose(glm::mat3(inst.transform)), g.normalToWorld);
        g.mesh      = inst.mesh;
        g.lightBase = -1;
        const Mesh& m = scene.meshes[inst.mesh];
        if (offs[inst.mesh].emissiveCount == 0) continue;
        g.lightBase = int32_t(lights.size());
        for (uint32_t t = 0; t < m.triangleCount(); ++t) {
            const Material& mat = scene.materials[m.triMaterial[t]];
            if (!mat.isEmissive()) continue;
            const uint32_t a = m.indices[t * 3], b = m.indices[t * 3 + 1], c = m.indices[t * 3 + 2];
            const glm::vec3 p0 = glm::vec3(inst.transform * glm::vec4(m.positions[a], 1.0f));
            const glm::vec3 p1 = glm::vec3(inst.transform * glm::vec4(m.positions[b], 1.0f));
            const glm::vec3 p2 = glm::vec3(inst.transform * glm::vec4(m.positions[c], 1.0f));
            const glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
            const float area = 0.5f * glm::length(cr);
            GpuTriLight L{};
            L.p0       = toF3(p0);
            L.e1       = toF3(p1 - p0);
            L.e2       = toF3(p2 - p0);
            L.area     = std::max(area, 1e-12f);
            L.n        = toF3(area > 0.0f ? glm::normalize(cr) : glm::vec3(0, 1, 0));
            L.material = m.triMaterial[t];
            if (!m.uvs.empty()) {
                L.uv0 = make_float2(m.uvs[a].x, m.uvs[a].y);
                L.uv1 = make_float2(m.uvs[b].x, m.uvs[b].y);
                L.uv2 = make_float2(m.uvs[c].x, m.uvs[c].y);
            }
            float strength = lum(mat.emissive);
            if (mat.emissiveTex.valid()) {
                const GpuImage& img = *scene.images[size_t(mat.emissiveTex.image)];
                const int c = mat.emissiveTex.channel;
                glm::vec3 mean;
                for (int k = 0; k < 3; ++k) {
                    const int ck = c >= 0 ? c : k;
                    mean[k] = img.channelMean[ck] * mat.emissiveTex.scale[ck] + mat.emissiveTex.bias[ck];
                }
                strength = lum(mat.emissive * glm::max(mean, glm::vec3(0.0f)));
                if (!(strength > 0.0f)) strength = 0.5f * lum(mat.emissive);
            }
            power.push_back(area * std::max(strength, 0.0f));
            lights.push_back(L);
        }
    }
    instances_.upload(ginst);

    double totalPower = 0.0;
    for (float p : power) totalPower += p;
    if (!lights.empty() && totalPower > 0.0) {
        std::vector<float> cdf(lights.size() + 1, 0.0f);
        double run = 0.0;
        for (size_t i = 0; i < lights.size(); ++i) {
            lights[i].selectPdf = float(power[i] / totalPower);
            run += power[i];
            cdf[i + 1] = float(run / totalPower);
        }
        cdf.back() = 1.0f;
        triLights_.upload(lights);
        triLightCdf_.upload(cdf);
        numTriLights_ = uint32_t(lights.size());
    } else {
        // Keep the per-instance indices valid even without lights.
        for (auto& g : ginst) g.lightBase = -1;
        instances_.upload(ginst);
        numTriLights_ = 0;
    }
    mem_.lightBytes = triLights_.bytes + triLightCdf_.bytes;

    buildAccelerationStructures(scene, geomFlags, progress);

    params_.tlas            = tlas_;
    params_.meshes          = meshes_.as<GpuMesh>();
    params_.instances       = instances_.as<GpuInstance>();
    params_.materials       = materials_.as<GpuMaterial>();
    params_.textures        = textures_.as<cudaTextureObject_t>();
    params_.triLights       = triLights_.as<GpuTriLight>();
    params_.triLightCdf     = triLightCdf_.as<float>();
    params_.numTriLights    = numTriLights_;
    resetAccumulation();

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[OptiX] scene built in %.2f s: %zu BLAS (%.1f MB compacted from %.1f MB), TLAS %.1f MB, "
                "%u emissive triangles\n",
                sec, gasHandles_.size(), mem_.blasBytes / 1048576.0, mem_.blasUncompactedBytes / 1048576.0,
                mem_.tlasBytes / 1048576.0, numTriLights_);
}

void OptixRenderer::buildAccelerationStructures(const Scene& scene, const std::vector<uint32_t>& geomFlags,
                                               LoadProgress* progress) {
    const size_t numMeshes = scene.meshes.size();
    gasHandles_.assign(numMeshes, 0);
    gasBuffers_.clear();
    gasBuffers_.resize(numMeshes);

    OptixAccelBuildOptions opts{};
    opts.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    opts.operation  = OPTIX_BUILD_OPERATION_BUILD;

    // Per-mesh build inputs (pointers into the concatenated geometry buffers).
    std::vector<CUdeviceptr>      vertexPtr(numMeshes);
    std::vector<OptixBuildInput>  inputs(numMeshes);
    std::vector<uint32_t>         flags(geomFlags);
    std::vector<OptixAccelBufferSizes> sizes(numMeshes);
    size_t vOff = 0, tOff = 0;
    for (size_t i = 0; i < numMeshes; ++i) {
        const Mesh& m = scene.meshes[i];
        vertexPtr[i] = positions_.dptr() + vOff * sizeof(float3);
        OptixBuildInput& bi = inputs[i];
        bi = {};
        bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        auto& ta = bi.triangleArray;
        ta.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
        ta.vertexStrideInBytes = sizeof(float3);
        ta.numVertices         = uint32_t(m.positions.size());
        ta.vertexBuffers       = &vertexPtr[i];
        ta.indexFormat         = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        ta.indexStrideInBytes  = sizeof(uint3);
        ta.numIndexTriplets    = m.triangleCount();
        ta.indexBuffer         = indices_.dptr() + tOff * sizeof(uint3);
        ta.flags               = &flags[i];
        ta.numSbtRecords       = 1;
        OPTIX_CHECK(optixAccelComputeMemoryUsage(context_, &opts, &bi, 1, &sizes[i]));
        vOff += m.positions.size();
        tOff += m.triangleCount();
    }

    // Batched builds: one temp buffer (builds on one stream are serialised), bounded output memory.
    constexpr size_t kBatchBudget = size_t(384) << 20;
    DeviceBuffer compactedSizes;
    compactedSizes.alloc(sizeof(uint64_t) * std::max<size_t>(numMeshes, 1));
    DeviceBuffer temp;
    size_t i0 = 0;
    while (i0 < numMeshes) {
        size_t i1 = i0, outBytes = 0, tempBytes = 0;
        while (i1 < numMeshes && (i1 == i0 || outBytes + sizes[i1].outputSizeInBytes <= kBatchBudget)) {
            outBytes += sizes[i1].outputSizeInBytes;
            tempBytes = std::max(tempBytes, sizes[i1].tempSizeInBytes);
            ++i1;
        }
        if (temp.bytes < tempBytes) temp.alloc(tempBytes);

        std::vector<DeviceBuffer> uncompacted(i1 - i0);
        for (size_t i = i0; i < i1; ++i) {
            uncompacted[i - i0].alloc(sizes[i].outputSizeInBytes);
            OptixAccelEmitDesc emit{};
            emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
            emit.result = compactedSizes.dptr() + i * sizeof(uint64_t);
            OPTIX_CHECK(optixAccelBuild(context_, stream_, &opts, &inputs[i], 1, temp.dptr(), temp.bytes,
                                        uncompacted[i - i0].dptr(), sizes[i].outputSizeInBytes, &gasHandles_[i], &emit, 1));
            mem_.blasUncompactedBytes += sizes[i].outputSizeInBytes;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<uint64_t> compacted(i1 - i0);
        CUDA_CHECK(cudaMemcpy(compacted.data(), compactedSizes.as<uint64_t>() + i0, compacted.size() * sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        for (size_t i = i0; i < i1; ++i) {
            const size_t c = size_t(compacted[i - i0]);
            if (c > 0 && c < sizes[i].outputSizeInBytes) {
                gasBuffers_[i].alloc(c);
                OPTIX_CHECK(optixAccelCompact(context_, stream_, gasHandles_[i], gasBuffers_[i].dptr(), c, &gasHandles_[i]));
            } else {
                gasBuffers_[i] = std::move(uncompacted[i - i0]);
            }
            mem_.blasBytes += gasBuffers_[i].bytes;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        i0 = i1;  // 'uncompacted' buffers are released here
        if (progress)
            progress->update(float(double(i1) / double(numMeshes)),
                             "Bottom-level structures: " + std::to_string(i1) + " / " + std::to_string(numMeshes) + " meshes");
    }
    temp.free();

    // ---- TLAS ---------------------------------------------------------------------------
    std::vector<OptixInstance> oi(scene.instances.size());
    for (size_t i = 0; i < scene.instances.size(); ++i) {
        const Instance& inst = scene.instances[i];
        OptixInstance& o = oi[i];
        o = {};
        const glm::mat4& M = inst.transform;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) o.transform[r * 4 + c] = M[c][r];
        o.instanceId        = uint32_t(i);
        o.sbtOffset         = 0;
        o.visibilityMask    = 255;
        o.flags             = OPTIX_INSTANCE_FLAG_NONE;
        o.traversableHandle = gasHandles_[inst.mesh];
    }
    if (oi.empty()) {
        tlas_ = 0;
        return;
    }
    instanceBuffer_.upload(oi);
    OptixBuildInput ib{};
    ib.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    ib.instanceArray.instances    = instanceBuffer_.dptr();
    ib.instanceArray.numInstances = uint32_t(oi.size());
    OptixAccelBuildOptions iopts{};
    iopts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    iopts.operation  = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes isz{};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(context_, &iopts, &ib, 1, &isz));
    DeviceBuffer itemp;
    itemp.alloc(isz.tempSizeInBytes);
    iasBuffer_.alloc(isz.outputSizeInBytes);
    OPTIX_CHECK(optixAccelBuild(context_, stream_, &iopts, &ib, 1, itemp.dptr(), itemp.bytes, iasBuffer_.dptr(),
                                iasBuffer_.bytes, &tlas_, nullptr, 0));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    mem_.tlasBytes = iasBuffer_.bytes + instanceBuffer_.bytes;
}

// ---------------------------------------------------------------------------
void OptixRenderer::updateLighting(const Scene& scene, const RenderSettings& s) {
    GpuEnvironment& e = params_.env;
    e = {};
    const EnvironmentLight& env = scene.env;
    if (env.valid && env.image) {
        const glm::mat3 userRot = glm::mat3(glm::rotate(glm::mat4(1.0f), glm::radians(s.envRotationDeg), glm::vec3(0, 1, 0)));
        const glm::mat3 l2w = userRot * env.localToWorld;
        rowsFromMat3(l2w, e.localToWorld);
        rowsFromMat3(glm::transpose(l2w), e.worldToLocal);
        e.tex             = env.image->tex;
        e.func            = env.dFunc;
        e.condCdf         = env.dCondCdf;
        e.rowIntegral     = env.dRowIntegral;
        e.margCdf         = env.dMargCdf;
        e.margIntegral    = env.margIntegral;
        e.width           = env.image->width;
        e.height          = env.image->height;
        e.tint            = toF3(env.tint() * s.envIntensityScale);
        e.enabled         = (s.envIntensityScale > 0.0f && env.margIntegral > 0.0f) ? 1 : 0;
        e.visibleToCamera = s.envVisibleToCamera ? 1 : 0;
    }

    // Distant lights (brightest first, up to kMaxDistantLights).  Within the type, each is
    // picked half by irradiance, half uniformly, so a weak fill light still gets samples.
    for (GpuDistantLight& d : params_.distant) d = {};
    const size_t nDist = std::min(scene.distantLights.size(), size_t(kMaxDistantLights));
    if (scene.distantLights.size() > nDist && !warnedDistant_) {
        std::fprintf(stderr, "Warning: %zu distant lights, only the %d brightest are used\n", scene.distantLights.size(),
                     kMaxDistantLights);
        warnedDistant_ = true;
    }
    float distLum = 0.0f;
    uint32_t numDist = 0;
    for (size_t i = 0; i < nDist; ++i) {
        const DistantLight& L = scene.distantLights[i];
        const glm::vec3 E = L.irradiance();
        if (lum(E) <= 0.0f) continue;
        GpuDistantLight& d = params_.distant[numDist++];
        const glm::vec3 dir = glm::normalize(L.direction);
        const float half = glm::radians(std::clamp(L.angleDeg, 0.0f, 20.0f) * 0.5f);
        d.direction   = toF3(dir);
        d.cosThetaMax = std::cos(half);
        d.radiance = half > 1e-5f ? toF3(E / (2.0f * glm::pi<float>() * (1.0f - d.cosThetaMax))) : toF3(E);
        if (half <= 1e-5f) d.cosThetaMax = 1.0f;
        const glm::vec3 t = glm::normalize(std::abs(dir.y) < 0.99f ? glm::cross(dir, glm::vec3(0, 1, 0)) : glm::cross(dir, glm::vec3(1, 0, 0)));
        d.tangent   = toF3(t);
        d.bitangent = toF3(glm::cross(dir, t));
        d.enabled   = 1;
        d.selectPdf = lum(E);  // normalised below
        distLum += lum(E);
    }
    for (uint32_t i = 0; i < numDist; ++i)
        params_.distant[i].selectPdf = 0.5f * params_.distant[i].selectPdf / distLum + 0.5f / float(numDist);
    params_.numDistant = numDist;

    // Local (rect / disk / sphere) lights, picked half by flux, half uniformly.
    std::vector<GpuLocalLight> local;
    double localFlux = 0.0;
    for (const LocalLight& L : scene.localLights) {
        if (L.power() <= 0.0f) continue;
        GpuLocalLight g{};
        g.type      = L.type == LocalLight::Rect     ? LOCAL_LIGHT_RECT
                      : L.type == LocalLight::Disk   ? LOCAL_LIGHT_DISK
                      : L.type == LocalLight::Sphere ? LOCAL_LIGHT_SPHERE
                                                     : LOCAL_LIGHT_POINT;
        g.center    = toF3(L.center);
        g.axisU     = toF3(L.axisU);
        g.axisV     = toF3(L.axisV);
        g.normal    = toF3(L.normal);
        g.halfU     = L.halfU;
        g.halfV     = L.halfV;
        g.radius    = L.radius;
        g.area      = L.area;
        g.radiance  = toF3(L.radiance);
        g.spotAxis  = toF3(L.spotAxis);
        g.spotCos   = -2.0f;  // no cone
        g.spotSmooth = 0.0f;
        if (L.spot) {
            g.spotCos    = std::cos(glm::radians(std::clamp(L.coneAngleDeg, 0.0f, 180.0f)));
            g.spotSmooth = (1.0f - g.spotCos) * L.coneSoftness;
        }
        g.selectPdf = L.power();
        localFlux += L.power();
        local.push_back(g);
    }
    for (GpuLocalLight& g : local) g.selectPdf = float(0.5 * g.selectPdf / localFlux + 0.5 / double(local.size()));
    if (!local.empty()) localLights_.upload(local);
    params_.localLights    = local.empty() ? nullptr : localLights_.as<GpuLocalLight>();
    params_.numLocalLights = uint32_t(local.size());

    // Light-type selection probabilities.
    const float wEnv = e.enabled ? 1.0f : 0.0f;
    const float wDist = numDist > 0 ? 1.0f : 0.0f;
    const float wTri = numTriLights_ > 0 ? 1.0f : 0.0f;
    const float wLocal = local.empty() ? 0.0f : 1.0f;
    const float sum = wEnv + wDist + wTri + wLocal;
    params_.pSelectEnv     = sum > 0 ? wEnv / sum : 0.0f;
    params_.pSelectDistant = sum > 0 ? wDist / sum : 0.0f;
    params_.pSelectTri     = sum > 0 ? wTri / sum : 0.0f;
    params_.pSelectLocal   = sum > 0 ? wLocal / sum : 0.0f;
}

// ---------------------------------------------------------------------------
void OptixRenderer::freeFrame() {
    for (DeviceBuffer* b : {&accumBeauty_, &accumAlbedo_, &accumNormal_, &beauty_, &albedo_, &normal_, &denoised_, &rayCounts_})
        b->free();
}

void OptixRenderer::resize(int width, int height) {
    width = std::max(width, 1);
    height = std::max(height, 1);
    if (width == width_ && height == height_) return;
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    width_ = width;
    height_ = height;
    const size_t n = size_t(width) * height;
    freeFrame();
    for (DeviceBuffer* b : {&accumBeauty_, &accumAlbedo_, &accumNormal_, &beauty_, &albedo_, &normal_, &denoised_})
        b->alloc(n * sizeof(float4));
    rayCounts_.alloc(n * sizeof(uint32_t));
    mem_.frameBytes = n * (7 * sizeof(float4) + sizeof(uint32_t));
    denoiser_.setup(uint32_t(width), uint32_t(height), stream_);
    mem_.denoiserBytes = denoiser_.memoryBytes();
    resetAccumulation();
}

void OptixRenderer::resetAccumulation() {
    sampleCount_   = 0;
    denoisedValid_ = false;
    denoisedSpp_   = 0;
    resolvedValid_ = false;
    ++imageVersion_;
}

float OptixRenderer::trace(const Camera& cam, const RenderSettings& s, int spp) {
    if (!tlas_ || width_ <= 0 || spp <= 0) return 0.0f;
    glm::vec3 U, V, W;
    cam.rayBasis(float(width_) / float(height_), U, V, W);
    params_.width             = uint32_t(width_);
    params_.height            = uint32_t(height_);
    params_.sampleIndex       = sampleCount_;
    params_.samplesThisLaunch = uint32_t(spp);
    params_.frameSeed         = 0x9E3779B9u;
    params_.maxBounces        = std::clamp(s.maxBounces, 1, 32);
    params_.fireflyClamp      = s.fireflyClamp;
    params_.accumBeauty       = accumBeauty_.as<float4>();
    params_.accumAlbedo       = accumAlbedo_.as<float4>();
    params_.accumNormal       = accumNormal_.as<float4>();
    params_.rayCounts         = rayCounts_.as<uint32_t>();
    params_.camPos            = toF3(cam.position);
    params_.camForward        = toF3(glm::normalize(cam.forward()));
    params_.camNear           = cam.nearPlane;
    params_.camU              = toF3(U);
    params_.camV              = toF3(V);
    params_.camW              = toF3(W);

    CUDA_CHECK(cudaMemcpyAsync(launchParams_.ptr, &params_, sizeof(LaunchParams), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemsetAsync(rayTotal_.ptr, 0, sizeof(unsigned long long), stream_));
    CUDA_CHECK(cudaEventRecord(evStart_, stream_));
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, launchParams_.dptr(), sizeof(LaunchParams), &sbt_, uint32_t(width_),
                            uint32_t(height_), 1));
    CUDA_CHECK(cudaEventRecord(evStop_, stream_));
    launchReduceRayCounts(rayCounts_.as<uint32_t>(), width_ * height_, rayTotal_.as<unsigned long long>(), stream_);
    unsigned long long rays = 0;
    CUDA_CHECK(cudaMemcpyAsync(&rays, rayTotal_.ptr, sizeof(rays), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, evStart_, evStop_));
    lastRays_ = rays;
    sampleCount_ += uint32_t(spp);
    resolvedValid_ = false;
    return ms;
}

void OptixRenderer::resolve(const Camera& cam) {
    if (sampleCount_ == 0) return;
    const glm::vec3 F = cam.forward(), R = cam.right(), U = cam.up();
    launchResolve(accumBeauty_.as<float4>(), accumAlbedo_.as<float4>(), accumNormal_.as<float4>(), beauty_.as<float4>(),
                  albedo_.as<float4>(), normal_.as<float4>(), width_, height_, denoiser_.wantsCameraSpaceNormals(),
                  toF3(R), toF3(U), toF3(F), stream_);
    resolvedValid_ = true;
    ++imageVersion_;
}

void OptixRenderer::denoise() {
    if (!denoiser_.ready() || sampleCount_ == 0) return;
    if (!resolvedValid_) return;
    CUDA_CHECK(cudaEventRecord(evStart_, stream_));
    denoiser_.denoise(stream_, beauty_.as<float4>(), albedo_.as<float4>(), normal_.as<float4>(), denoised_.as<float4>());
    CUDA_CHECK(cudaEventRecord(evStop_, stream_));
    CUDA_CHECK(cudaEventSynchronize(evStop_));
    CUDA_CHECK(cudaEventElapsedTime(&lastDenoiseMs_, evStart_, evStop_));
    denoisedValid_ = true;
    denoisedSpp_   = sampleCount_;
    ++imageVersion_;
}

void OptixRenderer::present(uchar4* dst, const RenderSettings& s, bool preferDenoised) {
    if (!dst || sampleCount_ == 0) return;
    const float4* src = (preferDenoised && denoisedValid_) ? denoised_.as<float4>() : beauty_.as<float4>();
    launchTonemap(src, dst, width_, height_, s.exposureEV, int(s.toneMapper), stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void OptixRenderer::meter(bool preferDenoised, std::vector<float>& cells, int& gw, int& gh) {
    cells.clear();
    gw = gh = 0;
    if (sampleCount_ == 0 || width_ <= 0 || height_ <= 0) return;
    const float4* src = (preferDenoised && denoisedValid_) ? denoised_.as<float4>() : beauty_.as<float4>();
    meterGridSize(width_, height_, gw, gh);
    const size_t n = size_t(gw) * gh;
    if (meterCells_.bytes < n * sizeof(float)) meterCells_.alloc(n * sizeof(float));
    launchMeterLuminance(src, width_, height_, meterCells_.as<float>(), gw, gh, stream_);
    cells.resize(n);
    CUDA_CHECK(cudaMemcpyAsync(cells.data(), meterCells_.as<float>(), n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

}  // namespace gpt
