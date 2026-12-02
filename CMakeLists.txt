# =============================================================================
#  GPU Path Tracer  -  OptiX 8/9 + CUDA + OpenGL 4.6 + OpenUSD (TinyUSDZ)
#  Target: NVIDIA Blackwell (sm_100 / sm_120) on Windows 11, vcpkg x64-windows
# =============================================================================
cmake_minimum_required(VERSION 3.25)

if(NOT DEFINED VCPKG_TARGET_TRIPLET)
    set(VCPKG_TARGET_TRIPLET "x64-windows" CACHE STRING "vcpkg triplet")
endif()
if(NOT DEFINED CMAKE_TOOLCHAIN_FILE AND DEFINED ENV{VCPKG_ROOT})
    set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" CACHE FILEPATH "vcpkg toolchain")
endif()

# Blackwell SASS for both shipping variants + PTX for forward compatibility.
#   sm_100 : GB100/GB200 data-center Blackwell
#   sm_120 : GB20x consumer / workstation Blackwell (RTX 5080, RTX PRO 2000)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "100-real;120-real;120-virtual" CACHE STRING "CUDA SASS/PTX targets")
endif()

project(GPUPathTracer
    VERSION 1.0.0
    DESCRIPTION "GPU Path Tracer - OptiX progressive path tracer with OpenGL navigation"
    LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

include(FetchContent)

# -----------------------------------------------------------------------------
#  CUDA Toolkit (12.8+ required for Blackwell sm_120)
# -----------------------------------------------------------------------------
# Deliberately NOT find_package(CUDAToolkit): it searches for every library in the
# toolkit (cuBLAS, cuFFT, NPP, cuFile, ...) and re-searches the ones missing on
# Windows on every configure (~13-18 s here). We only need the CUDA runtime, which
# the CUDA language support enabled by project() already provides.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    message(FATAL_ERROR "CUDA Toolkit 12.8 or newer is required (found ${CMAKE_CUDA_COMPILER_VERSION})")
endif()
get_filename_component(PT_CUDA_BIN_DIR "${CMAKE_CUDA_COMPILER}" DIRECTORY)
message(STATUS "CUDA Toolkit ${CMAKE_CUDA_COMPILER_VERSION} : ${PT_CUDA_BIN_DIR}")

# -----------------------------------------------------------------------------
#  OptiX SDK headers (8.1 / 9.x). The OptiX runtime ships inside the NVIDIA
#  driver; only headers are needed at build time.
#  Discovery order:  -DOptiX_INSTALL_DIR=...  ->  $ENV{OptiX_INSTALL_DIR}
#                    -> default SDK install folders -> GitHub NVIDIA/optix-dev
# -----------------------------------------------------------------------------
set(OptiX_INSTALL_DIR "$ENV{OptiX_INSTALL_DIR}" CACHE PATH "Path to the NVIDIA OptiX SDK root")
set(OPTIX_FETCH_TAG "v9.0.0" CACHE STRING "NVIDIA/optix-dev tag used when no local OptiX SDK is found")

file(GLOB _optix_default_sdks LIST_DIRECTORIES true
    "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9*"
    "C:/ProgramData/NVIDIA Corporation/OptiX SDK 8.1*")
list(SORT _optix_default_sdks ORDER DESCENDING)
set(_optix_hints "")
foreach(_d IN LISTS _optix_default_sdks)
    list(APPEND _optix_hints "${_d}/include")
endforeach()

find_path(OptiX_INCLUDE_DIR
    NAMES optix.h
    HINTS "${OptiX_INSTALL_DIR}/include" ${_optix_hints}
    NO_DEFAULT_PATH)

if(NOT OptiX_INCLUDE_DIR)
    message(STATUS "OptiX SDK not found locally - fetching headers from NVIDIA/optix-dev (${OPTIX_FETCH_TAG})")
    FetchContent_Declare(optix_dev
        GIT_REPOSITORY https://github.com/NVIDIA/optix-dev.git
        GIT_TAG        ${OPTIX_FETCH_TAG}
        GIT_SHALLOW    TRUE
        SOURCE_SUBDIR  _headers_only_no_cmake_)
    FetchContent_MakeAvailable(optix_dev)
    set(OptiX_INCLUDE_DIR "${optix_dev_SOURCE_DIR}/include" CACHE PATH "OptiX include dir" FORCE)
endif()
if(NOT EXISTS "${OptiX_INCLUDE_DIR}/optix_denoiser_tiling.h")
    message(FATAL_ERROR "OptiX headers at '${OptiX_INCLUDE_DIR}' are incomplete (optix_denoiser_tiling.h missing)")
endif()
file(STRINGS "${OptiX_INCLUDE_DIR}/optix.h" _optix_ver_line REGEX "^#define OPTIX_VERSION [0-9]+")
string(REGEX REPLACE "^#define OPTIX_VERSION ([0-9]+).*" "\\1" OptiX_VERSION "${_optix_ver_line}")
message(STATUS "OptiX headers: ${OptiX_INCLUDE_DIR} (OPTIX_VERSION ${OptiX_VERSION})")
if(OptiX_VERSION LESS 80100)
    message(FATAL_ERROR "OptiX 8.1 or newer is required (found ${OptiX_VERSION})")
endif()

# -----------------------------------------------------------------------------
#  vcpkg packages
# -----------------------------------------------------------------------------
find_package(SDL3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)
find_package(OpenImageIO CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

# -----------------------------------------------------------------------------
#  TinyUSDZ (C++14).  Uses ./third_party/tinyusdz when present, otherwise
#  fetches a pinned release.  Only the core USDA/USDC/USDZ readers + Tydra.
# -----------------------------------------------------------------------------
set(TINYUSDZ_GIT_TAG "v0.9.1" CACHE STRING "TinyUSDZ release tag")
set(TINYUSDZ_BUILD_TESTS            OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_BUILD_BENCHMARKS       OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_BUILD_EXAMPLES         OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_BUILD_SHARED_LIBS      OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_C_API             OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_PYTHON            OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_TYDRA             ON  CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_USD_TO_GLTF       OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_TOOL_USDA_PARSER  OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_TOOL_USDC_PARSER  OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_AUDIO             OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_EXR               OFF CACHE BOOL "" FORCE) # OpenImageIO handles EXR
set(TINYUSDZ_WITH_TIFF              OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_USDOBJ            OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_USDFBX            OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_USDVOX            OFF CACHE BOOL "" FORCE)
set(TINYUSDZ_WITH_OPENSUBDIV        OFF CACHE BOOL "" FORCE)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tinyusdz/CMakeLists.txt")
    message(STATUS "TinyUSDZ: using third_party/tinyusdz")
    add_subdirectory(third_party/tinyusdz EXCLUDE_FROM_ALL)
    set(TINYUSDZ_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tinyusdz/src")
else()
    message(STATUS "TinyUSDZ: fetching ${TINYUSDZ_GIT_TAG}")
    FetchContent_Declare(tinyusdz
        GIT_REPOSITORY https://github.com/lighttransport/tinyusdz.git
        GIT_TAG        ${TINYUSDZ_GIT_TAG}
        GIT_SHALLOW    TRUE
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(tinyusdz)
    set(TINYUSDZ_SRC_DIR "${tinyusdz_SOURCE_DIR}/src")
endif()
include(cmake/PatchTinyUSDZ.cmake)
# TinyUSDZ is written against C++14; keep it there even though we build C++20.
set_target_properties(tinyusdz_static PROPERTIES CXX_STANDARD 14 FOLDER "third_party")
if(MSVC)
    target_compile_options(tinyusdz_static PRIVATE /bigobj /W0 /utf-8)
endif()

# -----------------------------------------------------------------------------
#  OptiX device programs -> OptiX-IR (primary) + PTX (fallback) -> embedded C++
#  The NVIDIA driver JIT-compiles the device code for the installed GPU.  If the
#  driver is older than the CUDA toolkit (e.g. toolkit 13.3 / driver 13.2) it
#  rejects the newer OptiX-IR; the renderer then falls back to the PTX with its
#  ISA header lowered to what the driver supports.
# -----------------------------------------------------------------------------
set(OPTIX_IR_ARCH "compute_100" CACHE STRING
    "Virtual arch for the OptiX device code (compute_100 runs on sm_100 and sm_120 Blackwell)")

set(PT_DEVICE_SRC      "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/pathtracer.cu")
set(PT_DEVICE_HEADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/SharedTypes.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/DeviceMath.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/Random.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/Bsdf.h")

set(_nvcc_host "")
if(MSVC)
    set(_nvcc_host -ccbin "${CMAKE_CXX_COMPILER}")
endif()
set(_nvcc_optix_flags
    ${_nvcc_host} -arch=${OPTIX_IR_ARCH} -rdc=true
    -std=c++17 -m64 --use_fast_math -lineinfo -Wno-deprecated-gpu-targets
    -I "${OptiX_INCLUDE_DIR}" -I "${CMAKE_CURRENT_SOURCE_DIR}/src")

set(PT_EMBED_SOURCES "")
foreach(_kind IN ITEMS optixir ptx)
    if(_kind STREQUAL "optixir")
        set(_flag "--optix-ir")
        set(_sym  "g_pathTracerOptixIr")
    else()
        set(_flag "--ptx")
        set(_sym  "g_pathTracerPtx")
        # CUDA 13 nvcc validates --ptx output with ptxas, which cannot resolve the
        # OptiX intrinsics (they are provided by the driver's OptiX compiler).
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
            list(APPEND _flag "--skip-ptx-semantics-check")
        endif()
    endif()
    set(_out   "${CMAKE_CURRENT_BINARY_DIR}/pathtracer.${_kind}")
    set(_embed "${CMAKE_CURRENT_BINARY_DIR}/generated/pathtracer_${_kind}.cpp")
    add_custom_command(
        OUTPUT  "${_out}"
        COMMAND "${CMAKE_CUDA_COMPILER}" ${_flag} ${_nvcc_optix_flags} -o "${_out}" "${PT_DEVICE_SRC}"
        DEPENDS "${PT_DEVICE_SRC}" ${PT_DEVICE_HEADERS}
        COMMENT "nvcc ${_flag}: pathtracer.cu -> pathtracer.${_kind}"
        VERBATIM)
    add_custom_command(
        OUTPUT  "${_embed}"
        COMMAND "${CMAKE_COMMAND}" -DINPUT_FILE=${_out} -DOUTPUT_FILE=${_embed} -DSYMBOL=${_sym}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedBinary.cmake"
        DEPENDS "${_out}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedBinary.cmake"
        COMMENT "Embedding pathtracer.${_kind}"
        VERBATIM)
    list(APPEND PT_EMBED_SOURCES "${_embed}")
endforeach()

# -----------------------------------------------------------------------------
#  Application
# -----------------------------------------------------------------------------
set(APP_NAME GPU_Path_Tracer)

add_executable(${APP_NAME}
    src/main.cpp
    src/core/Camera.h
    src/core/CudaCheck.h
    src/core/OptixCheck.h
    src/core/RenderSettings.h
    src/scene/Scene.h
    src/scene/Scene.cpp
    src/scene/UsdLoader.h
    src/scene/UsdLoader.cpp
    src/scene/ImageLoader.h
    src/scene/ImageLoader.cpp
    src/scene/EnvironmentCdf.h
    src/scene/EnvironmentCdf.cu
    src/render/GlRasterizer.h
    src/render/GlRasterizer.cpp
    src/render/OptixRenderer.h
    src/render/OptixRenderer.cpp
    src/render/OptixDenoiserWrapper.h
    src/render/OptixDenoiserWrapper.cpp
    src/render/PostProcess.h
    src/render/PostProcess.cu
    src/ui/HudOverlay.h
    src/ui/HudOverlay.cpp
    ${PT_DEVICE_HEADERS}
    ${PT_DEVICE_SRC}
    ${PT_EMBED_SOURCES})

# pathtracer.cu is consumed by the custom OptiX-IR command, not the CUDA object compiler.
set_source_files_properties(${PT_DEVICE_SRC} PROPERTIES HEADER_FILE_ONLY ON)

target_include_directories(${APP_NAME} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${OptiX_INCLUDE_DIR}"
    "${TINYUSDZ_SRC_DIR}"
    "${TINYUSDZ_SRC_DIR}/external"
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})  # cuda_runtime.h etc. for the .cpp files

target_compile_definitions(${APP_NAME} PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS
    GLM_FORCE_RADIANS GLM_ENABLE_EXPERIMENTAL
)

# The static CUDA runtime (cudart_static) is linked by CMake's CUDA support.
set_target_properties(${APP_NAME} PROPERTIES CUDA_RUNTIME_LIBRARY Static)

target_link_libraries(${APP_NAME} PRIVATE
    tinyusdz::tinyusdz_static
    SDL3::SDL3
    glad::glad
    glm::glm
    imgui::imgui
    implot::implot
    OpenImageIO::OpenImageIO
    OpenGL::GL)

set_target_properties(${APP_NAME} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(MSVC)
    target_compile_options(${APP_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W3 /utf-8 /permissive- /Zc:__cplusplus /MP>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8 --use_fast_math -lineinfo --extended-lambda -Wno-deprecated-gpu-targets>)
else()
    target_compile_options(${APP_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo --extended-lambda>)
endif()

source_group("Generated" FILES ${PT_EMBED_SOURCES})
source_group("Shaders" FILES ${PT_DEVICE_SRC} ${PT_DEVICE_HEADERS})
