# GPU Path Tracer

An interactive OpenUSD viewer for NVIDIA Blackwell GPUs. It combines a fast **OpenGL 4.6 rasterizer** for walkthroughs with a **progressive OptiX path tracer** and the **OptiX AI denoiser**. Both renderers share one camera and a zero-copy CUDA↔OpenGL pixel buffer.

| Mode | Key | What it does |
|---|---|---|
| 1 – OpenGL Raster *(default)* | `R` | PBR-lite shading, hemisphere ambient, one sun with 5×5 PCF shadow map. Runs at monitor refresh. |
| 2 – Progressive Path Trace | `T` | Freezes the camera and accumulates `batch_spp` samples per batch up to `max_spp`. Denoises every `denoise_spp` samples and again at the end. **Any WASD/QE key or captured mouse motion returns to Mode 1 immediately.** |
| 3 – Live Path Trace | `L` | 1–4 spp per frame, denoised every frame. Accumulation resets when the camera moves more than the thresholds and continues while you hold still. |

Tested on an **RTX PRO 2000 Blackwell Laptop GPU (8 GB, sm_120)**, Windows 11, CUDA 13.3, driver 595.79. The bundled test house reaches about **460 Mrays/s**; 1024 spp at 1280×720 takes about 20 s.

---

## 1. Requirements

* Windows 11 x64, NVIDIA Blackwell GPU (RTX 50xx / RTX PRO Blackwell). Other RTX GPUs work with a warning.
* NVIDIA driver **R570 or newer** (OptiX 9.0). Ideally use a driver that supports your CUDA toolkit version (see §6).
* Visual Studio 2022 or 2026 with *Desktop development with C++*.
* **CUDA Toolkit 12.8+** (13.x tested), **CMake 3.25+**, Ninja (ships with Visual Studio), Git.
* **vcpkg** with the `VCPKG_ROOT` environment variable set.
* *Optional:* the **NVIDIA OptiX SDK 8.1 / 9.x**. If CMake doesn't find it, it fetches the official OptiX headers from [`NVIDIA/optix-dev`](https://github.com/NVIDIA/optix-dev) (`OPTIX_FETCH_TAG`, default `v9.0.0`). The OptiX runtime itself ships with the driver.

## 2. Dependencies (vcpkg classic mode, triplet `x64-windows`)

Install the packages once into your vcpkg clone. The presets expect it at **`%USERPROFILE%\source\repos\vcpkg`**:

```bat
cd %USERPROFILE%\source\repos\vcpkg
vcpkg install sdl3 glad glm "imgui[sdl3-binding,opengl3-binding]" implot openimageio --triplet x64-windows
```

The presets set the toolchain file to that clone explicitly and turn vcpkg manifest mode off, so configure uses the installed packages directly. The explicit path is needed because Visual Studio's developer environment (`vcvars64.bat`, which VS Code CMake Tools also uses) points `VCPKG_ROOT` at Visual Studio's own bundled vcpkg. `vcpkg.json` stays in the repo as a dependency list with a pinned `builtin-baseline`, but the presets don't use it.

If your vcpkg clone is somewhere else, override the toolchain in a git-ignored `CMakeUserPresets.json`. Don't edit `CMakePresets.json`. User presets need their own names:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "my-release",
      "displayName": "Release (my vcpkg)",
      "inherits": "release",
      "binaryDir": "${sourceDir}/build/release",
      "cacheVariables": { "CMAKE_TOOLCHAIN_FILE": "D:/tools/vcpkg/scripts/buildsystems/vcpkg.cmake" }
    }
  ]
}
```

In presets, use `$env{USERPROFILE}`, not `${userHome}`. `${userHome}` is a VS Code CMake Tools extension, and the plain `cmake` CLI rejects the entire presets file when it appears. The toolchain file is read only on the *first* configure of a build folder. If you switch an existing folder to a different vcpkg, or between manifest and classic mode, delete the folder first.

CMake also fetches **TinyUSDZ v0.9.1**. If `third_party/tinyusdz` exists, it uses that copy instead. CMake applies one small fix to it automatically (see §6).

## 3. Build

There are two presets, **Release** and **Debug**. They build into `build/release` and `build/debug`; the executable and all DLLs go to `build/<preset>/bin/GPU_Path_Tracer.exe`. A completely fresh configure and build takes about 2 minutes, most of which is fetching and compiling TinyUSDZ.

### VS Code

1. Install the *C/C++* and *CMake Tools* extensions, then open this folder.
2. Select the configure preset **Release** or **Debug**. If asked for a kit, pick *Visual Studio … amd64*.
3. Run **CMake: Build**.
4. Press F5 to launch the bundled test scene (see `.vscode/launch.json`).

### Command line

From an **x64 Native Tools Command Prompt for VS**:

```bat
cmake --preset release
cmake --build --preset release
```

Useful cache variables:

| Variable | Default | Meaning |
|---|---|---|
| `OptiX_INSTALL_DIR` | `$ENV{OptiX_INSTALL_DIR}` | OptiX SDK root (otherwise headers are fetched) |
| `CMAKE_CUDA_ARCHITECTURES` | `100-real;120-real;120-virtual` | SASS for sm_100 and sm_120, plus PTX for newer GPUs |
| `OPTIX_IR_ARCH` | `compute_100` | Virtual arch of the OptiX device code (runs on sm_100 and sm_120) |
| `TINYUSDZ_GIT_TAG` | `v0.9.1` | TinyUSDZ release |

The OptiX programs in `src/shaders/pathtracer.cu` are compiled twice, to **OptiX-IR** and to **PTX**. Both are embedded into the executable through `cmake/EmbedBinary.cmake`, so no loose `.ptx` files are needed at runtime.

## 4. Run

```bat
GPU_Path_Tracer.exe path\to\house_scene.usdc
```

| Option | |
|---|---|
| `--env <file.exr>` | Override or provide the dome-light HDR |
| `--env-rotation <deg>` | Extra yaw for the dome |
| `--size <W>x<H>` | Window size (default 1600×900) |
| `--mode raster\|pt\|live` | Start mode |
| `--spp <n>` / `--batch <n>` / `--bounces <n>` | `max_spp` / `batch_spp` / max bounce depth |
| `--exposure <ev>` | Exposure in EV (default +3) |
| `--screenshot <file.png>` `--exit` | Save a PNG when converged (pt/live) or after 5 frames (raster), then quit (batch rendering) |
| `--texture-budget-mb <n>` | Path-tracer texture VRAM budget (default: 45% of the GPU's VRAM, see §6) |
| `--max-texture-size <n>` | Force the max texture resolution in px instead of choosing it from the budget |
| `--no-vsync`, `--hide-hud`, `--no-glass-by-name` | |

Example offline render:

```bat
GPU_Path_Tracer.exe house.usdc --mode pt --spp 2048 --size 1920x1080 --screenshot render.png --exit
```

Set `GPT_USD_DEBUG=1` to print the prim tree, light parameters and so on while loading.

### Controls

| Input | Action |
|---|---|
| **RMB hold**, **Tab** or **Shift + ~** | Capture the mouse for fly-look (release the button, or press Tab / Shift + ~ again) |
| `W`/`S`, `A`/`D`, `Q`/`E` | Forward/back along the view, strafe, world down/up |
| Mouse wheel / `Shift` | Fly-speed multiplier / ×4 boost |
| `T`, `L`, `R` | Progressive, Live (toggle), Raster |
| `F1` / `H` | Toggle the HUD |
| `+` / `-` (main row or keypad) | Exposure ±0.25 EV per press, repeats while held (tone mapping only, no re-trace) |
| `F12` | Screenshot (`screenshot_<time>.png`) |
| `Esc` | Quit |

The HUD exposes `max_spp` (16–16384), `batch_spp` (1–256), `denoise_spp` (16–1024) with **Denoise Now** and **Show Denoised vs. Raw**, exposure (−10…+10 EV, applied in the tone-map kernel without re-tracing), ACES / AgX / linear tone mapping, max bounces (2–16), firefly clamp, the Live-mode position and rotation thresholds, dome intensity and rotation, and a launch-time budget. Telemetry shows a VRAM bar plus an ImPlot graph of Mrays/s and frame/batch time.

### A test scene

`tools/make_test_scene.py` generates `assets/test_house/house.usdc` (and a `.usda` copy). This is a small Z-up "Blender-style" room covering everything the loader supports:
* a window with thin glass, textured floor (sRGB albedo and raw roughness), an alpha-cutout fence, and clearcoat / metal / emissive materials
* duplicated meshes and a PointInstancer
* a USD camera and a dome light whose 32-bit `sky.exr` contains a ~10⁴-radiance solar disc

The generated files are not in the repository (`/assets/` is git-ignored; `sky.exr` alone is ~25 MB), so on a fresh clone you create them once.

**1. Install Python 3** (64-bit, 3.10 or newer; tested with 3.14). Get it from [python.org](https://www.python.org/downloads/windows/) or with `winget install Python.Python.3.13`. Check it from a new terminal:

```bat
python --version
```

**2. Create a virtual environment in the repo and install the two packages.** `usd-core` is Pixar's official OpenUSD Python package; it writes and validates the `.usdc`. `numpy` generates the textures. The `.venv` folder is git-ignored.

```bat
cd path\to\GPU_Path_Tracer
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install usd-core numpy
```

Calling `.venv\Scripts\python.exe` directly avoids having to activate the environment, which in PowerShell can be blocked by the execution policy.

**3. Generate the scene.**

```bat
.venv\Scripts\python.exe tools\make_test_scene.py
```

It takes a few seconds and creates:

```
assets/test_house/house.usdc          binary USD (what the app loads)
assets/test_house/house.usda          the same stage as readable text
assets/test_house/textures/sky.exr    32-bit float HDR sky with a bright sun
assets/test_house/textures/*.png      floor albedo / roughness, fence opacity
```

Re-running it overwrites these files. To write them elsewhere, pass a folder: `tools\make_test_scene.py D:\scenes\test_house`.

**4. Run it** after building (§3):

```bat
build\release\bin\GPU_Path_Tracer.exe assets\test_house\house.usdc
```

In VS Code, **F5** launches the same scene (see `.vscode/launch.json`).

## 5. Exporting from Blender

*File → Export → Universal Scene Description (.usdc)*: enable **Materials** (UsdPreviewSurface), **UV Maps**, **Normals** and **Export Textures** (relative `./textures/`). Export the World as a dome light, or pass `--env sky.exr`. Enable **Instancing** to keep linked duplicates as shared BLAS.

* **Glass:** UsdPreviewSurface has no transmission input, and Blender does not export it. Materials whose name contains `glass` or `glazing` become thin-walled architectural glass, and so does any material with constant `opacity < 1` (transmission = 1 − opacity). Opacity *textures*, or `opacityThreshold > 0`, are alpha cut-outs.
* **Up axis:** Z-up stages are converted to Y-up on load.
* **Dome orientation:** the code follows the USD/Hydra lat-long convention (+Y pole, u = 0.5 → +Z) together with the light's transform. If the sun lands in the wrong place, use **Dome Rotation** in the HUD or `--env-rotation`.

## 6. Implementation notes

**Code layout**

```
src/main.cpp                     Optimus exports, Blackwell device pick, SDL3/GL 4.6, interop check, state machine
src/core/                        Camera, RenderSettings, CUDA/OptiX error macros
src/scene/UsdLoader.*            TinyUSDZ stage + composition, Tydra meshes/materials, UsdLux, instancing
src/scene/ImageLoader.*          OpenImageIO -> pinned staging -> cudaArray / cudaTextureObject_t
src/scene/EnvironmentCdf.cu      GPU 2D marginal/conditional CDF, sun & sky statistics, procedural sky
src/render/OptixRenderer.*       context, OptiX-IR/PTX module, pipeline, SBT, compacted GAS + IAS, launches
src/render/OptixDenoiserWrapper.* AI denoiser (albedo + normal guides, automatic tiling)
src/render/PostProcess.cu        AOV resolve, exposure + ACES/AgX tone mapping, ray-count reduction
src/render/GlRasterizer.*        GL 4.6 navigation renderer, shadow map, PBO interop + blit
src/shaders/pathtracer.cu        raygen / closest-hit / any-hit / miss programs
src/shaders/Bsdf.h               principled BSDF (Lambert + GGX VNDF + clearcoat + thin glass)
src/ui/HudOverlay.*              Dear ImGui + ImPlot HUD
```

**GPU selection.** `NvOptimusEnablement` and `AmdPowerXpressRequestHighPerformance` are exported, and the CUDA device with the most SMs and `major >= 10` is chosen. `cudaGLGetDevices` then has to report that same device for the OpenGL context, or the app stops with a clear message.

**Scene and instancing.** Meshes are de-duplicated by content hash plus an exact comparison. Identical geometry therefore becomes a single compacted BLAS (`ALLOW_COMPACTION` + `optixAccelCompact`, built in batches) referenced by many TLAS instances. This covers USD instanceable prims, Blender linked duplicates and PointInstancer prototypes. Per-triangle material indices preserve GeomSubset bindings. One hit record per ray type is enough because shading data lives in `LaunchParams`. All-opaque meshes use `OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT`.

**Textures.** 8-bit colour textures are uploaded as `uchar4` with `sRGB = 1`, so the hardware does the decode. 16-bit colour is linearised on the CPU, because the texture unit only decodes 8-bit sRGB. Data maps stay 1, 2 or 4 channels to save VRAM, and the HDR dome is `float4`.

**VRAM texture budget.** Before loading any pixels, the loader reads the headers of every texture the scene uses and plans their resolution from the GPU's **total VRAM**:
* Path-tracer textures get 45% of VRAM. It is capped at free VRAM minus 2 GB, leaving room for geometry, BVHs, frame buffers and the denoiser.
* The rasterizer's mip-mapped copies get 6%.
* For each, it picks the largest power-of-two resolution cap (full, 16384 … 128 px) that fits. Only textures above the cap are shrunk, with 2×2 box steps; 8-bit sRGB colour is averaged in linear light.

An 8 GB GPU therefore downscales more than a 16 GB one. The decision is printed while loading, for example:

```
Texture budget: 7.9 GB VRAM total (6.9 GB free)
  path tracer: 478 textures, 6.37 GB at full resolution, budget 3.57 GB -> max 1024 px (2.01 GB)
  rasterizer : previews max 256 px (0.14 GB, budget 0.48 GB)
```

The scene summary then reports how many textures were downsized: `<n> of <total> textures downsized to fit the VRAM budget (max <cap> px)`, or `all textures loaded at full resolution`.

Override with `--texture-budget-mb` or `--max-texture-size`. The dome-light HDR is always kept at full resolution.

**Warnings.** Repeated USD/Tydra warnings are collapsed into one line each with a count; at most 25 distinct warnings are printed.

**Light transport.**
* *Next-event estimation:* the dome is importance-sampled through a luminance·sinθ 2D CDF built on the GPU, so shadow rays concentrate on the solar disc. Distant lights (cone sampling) and emissive triangles (chosen by a power CDF) are also sampled.
* *MIS:* NEE and BSDF sampling are combined with the power heuristic at every non-delta vertex, including exact env and triangle-light pdfs on BSDF hits.
* *Thin glass:* transmission is treated as **null scattering**: direction, MIS pdf and the last scattering vertex are carried through the window. Sunlight reaching the room through NEE (any-hit transmittance) is therefore never double counted by BSDF paths.
* Russian roulette starts at bounce 3. The firefly clamp only affects indirect contributions.

**Denoiser.** The OptiX denoiser runs with albedo and normal guides averaged over all jittered samples (first non-glass hit). On OptiX 9 the deprecated `OPTIX_DENOISER_MODEL_KIND_HDR` maps to `AOV`, which takes world-space normals. On OptiX 8.1 HDR is used with camera-space normals. If state plus scratch would not fit into free VRAM minus 512 MB, `optixUtilDenoiserInvokeTiled` runs automatically, with whole-image intensity and average colour.

**TDR safety and responsiveness.** A batch is split into adaptively sized `optixLaunch`es, each at most `launchBudgetMs` long (default 40 ms). Input is polled between launches, so navigation aborts a batch within one launch.

**Driver older than the toolkit.** If the driver rejects the newer OptiX-IR (for example toolkit 13.3 with a CUDA 13.2 driver), the renderer falls back to the embedded PTX. It lowers the PTX `.version` header to what the driver supports and prints a warning. Updating the driver removes the fallback.

**TinyUSDZ v0.9.1 workarounds**
* `cmake/PatchTinyUSDZ.cmake` edits the downloaded `crate-reader.cc` at configure time (idempotent). A prim and a property that share a name under the same parent no longer break `.usdc` loading with "Invalid path index". This happens with a PointInstancer's `rel prototypes` next to a `prototypes` scope, which is the layout Blender writes. If the expected code isn't found, for example after changing `TINYUSDZ_GIT_TAG`, configure prints a **warning** instead of failing silently.
* In the loader, some `DomeLight` and `DistantLight` inputs are read from the prim's generic property table when TinyUSDZ doesn't map them (only their default values; animated values are ignored):
  * `DomeLight`: `inputs:texture:file`, `exposure`, `intensity`, `color`
  * `DistantLight`: `intensity`, `color`, `exposure`, `angle`
* PointInstancers are also read from the layer's PrimSpecs, and composition runs only when the file has composition arcs.

**Known limitations**
* Only Dome, Distant and emissive-mesh lights are supported; Sphere, Rect and Disk lights are ignored.
* Textures always wrap (repeat) and have no mip-maps in the path tracer.
* Glass is thin-walled with delta reflection/refraction, so roughness is ignored.
* For files that need composition (references, payloads, sublayers, variants), TinyUSDZ v0.9.1 drops PointInstancer prototypes.
* Only the first UsdGeomCamera is used, and the first dome / distant light.
* The tiled-denoiser path is selected automatically but was not triggered in testing (the test scene fits in VRAM).
