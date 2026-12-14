# GPU Path Tracer

An interactive OpenUSD viewer for NVIDIA Blackwell GPUs. It combines a fast **OpenGL 4.6 rasterizer** for walkthroughs with a **progressive OptiX path tracer** and the **OptiX AI denoiser**. Both renderers share one camera and a zero-copy CUDA↔OpenGL pixel buffer.

`T` toggles between the two modes:

| Mode | What it does |
|---|---|
| OpenGL Raster *(default)* | PBR-lite shading, hemisphere ambient, one sun with 5×5 PCF shadow map, and the dome's HDR sky (plus the sun disc) as the background. Runs at monitor refresh. |
| Progressive Path Trace | Traces one sample per pixel per frame up to `max_spp`, and denoises every frame. You can keep navigating: accumulation restarts when the camera moves more than the thresholds, and continues while you hold still. |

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
| `--mode raster\|pt` | Start mode: OpenGL raster (default) or progressive path trace |
| `--spp <n>` / `--bounces <n>` | `max_spp` / max bounce depth |
| `--exposure <ev>` | Fixed exposure in EV; turns auto exposure off |
| `--no-auto-exposure` | Start with auto exposure off (exposure +3, or the USD camera's `ev_exposure`) |
| `--screenshot <file.png>` `--exit` | Save a PNG when converged (pt) or after 5 frames (raster), then quit (batch rendering) |
| `--texture-budget-mb <n>` | Path-tracer texture VRAM budget (default: 45% of the GPU's VRAM, see §6) |
| `--max-texture-size <n>` | Force the max texture resolution in px instead of choosing it from the budget |
| `--transmission auto\|thin\|solid` | How transmissive pieces render: decided per piece by shape (default), always thin, always solid (see §5) |
| `--usd-camera <name\|n>` | Start from a USD camera (prim name or index; an unknown name lists them). Its `userProperties:ev_exposure` sets the exposure when auto exposure is off (unless `--exposure` is given). The HUD's **USD Camera** list switches cameras at run time |
| `--tonemap agx\|aces\|linear` | Tone mapper (default AgX) |
| `--camera ex,ey,ez,tx,ty,tz` | Start camera: eye position and look-at target in the stage's own coordinates (as authored, e.g. Z-up), overriding the USD camera |
| `--no-denoise` | Start with the denoiser off (raw path-traced output) |
| `--no-vsync`, `--hide-hud` | |

Example offline render:

```bat
GPU_Path_Tracer.exe house.usdc --mode pt --spp 2048 --size 1920x1080 --screenshot render.png --exit
GPU_Path_Tracer.exe house.usdc --mode pt --spp 1024 --camera 6,11,1.5,7.6,13.7,1.3 --screenshot kitchen.png --exit
```

Set `GPT_USD_DEBUG=1` to print the prim tree, light parameters and so on while loading.

### Controls

| Input | Action |
|---|---|
| **RMB hold**, **Tab** or **Shift + ~** | Capture the mouse for fly-look (release the button, or press Tab / Shift + ~ again) |
| `W`/`S`, `A`/`D`, `Q`/`E` | Forward/back along the view, strafe, world down/up |
| Arrow keys | Pan (left / right) and tilt (up / down) without a mouse, 90°/s (×2 with `Shift`; rate in the HUD) |
| Mouse wheel / `Shift` | Fly-speed multiplier / ×4 boost |
| `T` | Toggle OpenGL raster / progressive path trace |
| `N` | Toggle the AI denoiser (off shows the raw accumulation) |
| `F1` / `H` | Toggle the HUD |
| `+` / `-` (main row or keypad) | Exposure ±0.25 EV per press (exposure compensation when auto exposure is on), repeats while held (tone mapping only, no re-trace) |
| `F12` | Screenshot (`screenshot_<time>.png`) |
| `Esc` | Quit |

The HUD exposes `max_spp` (16–16384), the denoiser on/off (`N`; off shows the raw accumulation), auto exposure (on by default) with exposure compensation (±5 EV) and adaptation time, or a manual exposure (−10…+10 EV); either way it is applied in the tone-map kernel without re-tracing, AgX (default) / ACES / linear tone mapping, max bounces (2–16), firefly clamp, the camera position and rotation thresholds that restart the accumulation, dome intensity and rotation. Telemetry shows a VRAM bar plus an ImPlot graph of Mrays/s and frame time.

### A test scene

`tools/make_test_scene.py` generates `assets/test_house/house.usdc` (and a `.usda` copy). This is a small Z-up "Blender-style" room:
* a window with thin glass that lets the sun beam into the room, a textured floor (sRGB albedo and raw roughness), crates, a gold metal sphere and a dim emissive ceiling panel (the window light dominates)
* a table holding two classic test scenes at real size (55.5 cm), each with its own small ceiling light. Their openings face the back wall, away from the window.
  * **the Cornell box:** red and green walls, a short block and a tall block
  * **Henrik Wann Jensen's photon-mapping box:** a mirror sphere and a glass sphere
  * Both boxes and the table legs share geometry, which tests BLAS de-duplication.
* a USD camera and a dome light whose 32-bit `sky.exr` contains a ~10⁴-radiance solar disc

The default camera looks towards the window, so it sees the boxes from the side. Fly around the table to look into the openings.

The glass sphere is solid, refracting glass: it shows an inverted view of the box and focuses the box light into a bright caustic on the floor beneath it. That caustic comes only from random light paths, so it needs more samples than the rest of the image to look smooth.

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
assets/test_house/textures/*.png      floor albedo / roughness
```

Re-running it overwrites these files. To write them elsewhere, pass a folder: `tools\make_test_scene.py D:\scenes\test_house`.

**4. Run it** after building (§3):

```bat
build\release\bin\GPU_Path_Tracer.exe assets\test_house\house.usdc
```

In VS Code, **F5** launches the same scene (see `.vscode/launch.json`).

## 5. Exporting from Blender

*File → Export → Universal Scene Description (.usdc)*: enable **Materials** (UsdPreviewSurface), **UV Maps**, **Normals** and **Export Textures** (relative `./textures/`). Export the World as a dome light, or pass `--env sky.exr`. Enable **Instancing** to keep linked duplicates as shared BLAS.

* **Opacity and transmission:** UsdPreviewSurface has no transmission input, so `opacity` carries it. Material and object names are never looked at; only the material values and the geometry decide:

  | `opacity` input | Rendered as |
  |---|---|
  | A texture whose values vary across the image, with `opacityThreshold > 0` | hard alpha cut-out at the threshold (leaves, fences, decals) |
  | A texture whose values vary, with `opacityThreshold = 0` | stochastic alpha: the ray passes straight through with probability 1 − α; shadows are attenuated by 1 − α |
  | A constant below `opacityThreshold` | fully cut away |
  | A constant `< 1` (a scalar, or a texture whose values are all the same, e.g. a 4×4 RGBA "glass" texture) | **transmission** = 1 − opacity: a dielectric with the material's `ior`, `roughness` and base colour as the tint |
  | 1 | opaque |

  Transmission is then decided **per connected piece of geometry** (welded vertices):
  * **Thin** (an open surface, or a closed one thinner than 4% of its width: window panes, shower panels, curtains, shelves). Smooth thin pieces let light pass straight through, so sunlight reaches rooms through windows cheaply. Rough thin pieces (roughness ≳ 0.1: curtains, frosted panes) scatter light diffusely through the sheet.
    * A thin piece that is **closed and consistently wound** (a pane modelled as a 6 mm box) is one sheet, not two: it is evaluated on the entry face only and the exit face is a no-op, for camera, bounce and shadow rays alike. Closed pieces with negative signed volume (inside-out) get their winding flipped on load.
    * Shadow rays pass through clear and **frosted** sheets (roughness ≤ 0.5), attenuated once per pane, so NEE finds the sun through a frosted window. Diffusing sheets (roughness > 0.5, e.g. a curtain) block shadow rays; their light arrives through the BSDF.
  * **Solid** (a closed piece with volume: wine glasses including the stem, bottles, lenses, glass balls). It refracts with Fresnel reflection and total internal reflection, smooth or rough (frosted).

  The load summary reports how many pieces became solid and thin, and how many materials use alpha. `GPT_USD_DEBUG=1` lists every transmissive piece with its material, thickness ratio and decision. Override the shape decision with `--transmission thin` or `--transmission solid`.
  * Solid pieces cast real shadows, as do rough thin ones (their light arrives through the BSDF instead). Light coming *through* them (caustics, a backlit curtain) is found only by random light paths, so it converges more slowly.
  * A glass object modelled as a single open surface (no wall thickness) renders as a thin sheet.
  * Textures are read with straight (unassociated) alpha, as UsdUVTexture defines, so an RGBA texture's colour is never darkened by its own alpha.
* **Up axis:** Z-up stages are converted to Y-up on load.
* **Dome orientation:** the code follows the USD/Hydra lat-long convention (+Y pole, u = 0.5 → +Z) together with the light's transform (this matches Blender's equirect mapping under the `rotateXYZ(90, 0, 90)` its exporter writes). The load summary prints where the sky texture's sun is (its disc, or the soft glow of a sky rendered without one) and where the `DistantLight` is, and adds a NOTE when they are more than 5° apart: the shadows then won't line up with the bright part of the sky. **Dome Rotation** in the HUD or `--env-rotation <deg>` adds that many degrees to the dome's azimuth (counter-clockwise seen from above). Rotating by the azimuth difference the summary reports puts the glow back around the sun.

## 6. Implementation notes

**Code layout**

```
src/main.cpp                     Optimus exports, Blackwell device pick, SDL3/GL 4.6, interop check, state machine
src/core/                        Camera, RenderSettings, auto-exposure metering, CUDA/OptiX error macros
src/scene/UsdLoader.*            TinyUSDZ stage + composition, Tydra meshes/materials, UsdLux, instancing
src/scene/ImageLoader.*          OpenImageIO -> pinned staging -> cudaArray / cudaTextureObject_t
src/scene/EnvironmentCdf.cu      GPU 2D marginal/conditional CDF, sun & sky statistics, procedural sky
src/render/OptixRenderer.*       context, OptiX-IR/PTX module, pipeline, SBT, compacted GAS + IAS, launches
src/render/OptixDenoiserWrapper.* AI denoiser (albedo + normal guides, automatic tiling)
src/render/PostProcess.cu        AOV resolve, exposure + ACES/AgX tone mapping, exposure meter, ray-count reduction
src/render/GlRasterizer.*        GL 4.6 navigation renderer, shadow map, HDR sky background, exposure meter, PBO interop + blit
src/shaders/pathtracer.cu        raygen / closest-hit / any-hit / miss programs
src/shaders/Bsdf.h               principled BSDF (Lambert + GGX VNDF + clearcoat + thin / solid, smooth / rough transmission)
src/ui/HudOverlay.*              Dear ImGui + ImPlot HUD
```

**GPU selection.** `NvOptimusEnablement` and `AmdPowerXpressRequestHighPerformance` are exported, and the CUDA device with the most SMs and `major >= 10` is chosen. `cudaGLGetDevices` then has to report that same device for the OpenGL context, or the app stops with a clear message.

**Scene and instancing.** Meshes are de-duplicated by content hash plus an exact comparison. Identical geometry therefore becomes a single compacted BLAS (`ALLOW_COMPACTION` + `optixAccelCompact`, built in batches) referenced by many TLAS instances. This covers USD instanceable prims, Blender linked duplicates and PointInstancer prototypes. Per-triangle material indices preserve GeomSubset bindings. One hit record per ray type is enough because shading data lives in `LaunchParams`. All-opaque meshes use `OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT`.

**Textures.** 8-bit colour textures are uploaded as `uchar4` with `sRGB = 1`, so the hardware does the decode. 16-bit colour is linearised on the CPU, because the texture unit only decodes 8-bit sRGB. Data maps stay 1, 2 or 4 channels to save VRAM, and the HDR dome is `float4`. Half and float sources (EXR) are kept as half-float and treated as linear (USD's `auto` colour space for float images), so values above 1 survive: an HDR `emissiveColor` map (e.g. a city backdrop at ~7× radiance) emits its full strength instead of being clipped to 1. The OpenGL preview stores such a texture as value ÷ its peak in 8 bits and multiplies the peak back.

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

**Loading screen.** The scene loads on a worker thread while the window's thread keeps handling window messages, so Windows never marks the window "Not Responding". It draws a progress bar with the current stage ("Parsing the USD file", "Converting meshes and materials (Tydra)", "Decoding and uploading textures", ...), the item being worked on (crate section, prim *n* / *N* and its path, texture file, mesh) and the elapsed time. The window title shows the percentage too. Each stage's share of the bar comes from measured timings of a large Blender export, so the bar moves roughly in proportion to time. The OptiX setup and BVH build also run on the worker. Only the OpenGL preview upload (about 0.3 s) runs on the window thread. Closing the window or pressing Esc during the load quits immediately.

**Tone mapping.** *AgX* (the default) compresses highlights in a log encoding and lets very bright colours desaturate towards white, as film and cameras do, so sunlit walls and skies keep their hue. *ACES* (Stephen Hill's fit of the ACES RRT + sRGB ODT) has more contrast and saturation, but bright saturated colours shift hue (orange skin turns yellow, blue skies cyan). *Linear* only clamps.

**Auto exposure.** On by default, it adapts the exposure to the view like a camera or the eye. Each image is reduced on the GPU to a grid of about 64 cells across, each holding the mean linear luminance of its pixels before exposure. Averaging linear values keeps a noisy path-traced image unbiased. The path tracer meters the image on screen (raw or denoised) with a small CUDA kernel, only when it changes. The OpenGL preview writes luminance to a second render target, box-filters it down with mipmaps and reads it back asynchronously (one frame late, no stall). The cells are then weighted towards the centre, the darkest and brightest 10% are ignored (so a sun disc, a lamp or a black corner can't swing it), and the remaining log-average is placed on mid-grey (18%), plus the **Exposure Comp.** offset. The exposure eases towards that target with the **Adaptation** time constant (0.25 s by default, 0.05–1 s), twice as slowly towards a darker view, as eyes adapt to the dark more slowly. The first reading applies at once, so there's no fade-in at startup, and scripted `--screenshot` runs apply every reading at once, so the saved image doesn't depend on timing. The preview and the path tracer light the scene differently (flat ambient against real, often mostly indirect, light), so each meters its own image, and the first reading after a mode switch (`T`) also applies at once instead of fading over from the other mode's exposure. The path tracer meters its first (denoised) sample before showing it. The preview meters one throw-away frame synchronously at the switch, so even its first frame is exposed correctly. Either way, normal adaptation continues from there. Turning auto exposure off keeps the current exposure. Windowless rooms are brightened all the way to mid-grey, as a phone camera would. Use a negative compensation or manual exposure to keep them dark.

**Warnings.** Repeated USD/Tydra warnings are collapsed into one line each with a count; at most 25 distinct warnings are printed.

**Light transport.**
* *Next-event estimation:* the dome is importance-sampled through a luminance·sinθ 2D CDF built on the GPU, so shadow rays concentrate on the solar disc. Distant lights (cone sampling), local lights and emissive triangles (chosen by a power CDF; a textured emitter's power uses its texture's mean colour) are also sampled. Up to 8 distant lights are used, brightest first. Within the distant and the local lights, each light is picked half by power and half uniformly, so a weak lamp next to a strong window light still gets samples.
* *Local lights (`RectLight`, `DiskLight`, `SphereLight`):* analytic shapes, not geometry in the BVH. NEE samples them (uniform area sampling for rects and disks, cone sampling for spheres) and every radiance ray is tested against them for MIS. So, as in USD and Blender, they don't cast shadows or block other light (a fill panel in front of a window doesn't shadow the sun coming through it). Rects and disks emit from their local −Z side. Radiance is `color` × `intensity` × 2^`exposure` (× the blackbody colour when `enableColorTemperature`), divided by the light's area when `normalize` is on. They are not seen directly by the camera (also not through clear glass), only in reflections and refractions and by the light they cast. The OpenGL preview adds the 8 brightest as unshadowed point-like lights.
* *Point and spot lights:* a `SphereLight` with radius 0 (Blender's point and spot lights with `treatAsPoint`) is a delta point light that only NEE reaches, with radiant intensity = flux / 4π. Its flux is π × `intensity` with `normalize` (as for any sphere, and how Blender writes P watts as `intensity` = P/π); a zero-radius sphere without `normalize` is read the same way, with a warning, since taken literally it would emit nothing. `treatAsPoint` on a sphere with a real radius is only a hint, so that sphere keeps its size. A `UsdLuxShapingAPI` cone (`shaping:cone:angle`, `shaping:cone:softness`) on any local light limits its emission to the cone around its local −Z. The edge is a smoothstep over the outer `softness` fraction of the cone's cosine range, which is Cycles' spot blend, so Blender spots round-trip. Its light-selection power counts only the emission inside the cone.
* *Colour temperature:* `colorTemperature` (with `enableColorTemperature`) on any light, the dome included, tints it with the Planckian-locus colour in linear Rec.709, normalised to luminance 1 like `UsdLuxBlackbodyTemperatureAsRgb`.
* *Near plane:* camera rays start at the camera's near plane, as the rasterizer clips. A USD camera placed behind a wall with its clip start past the wall (a common Blender trick) looks into the room. The ray directions are unchanged, so the field of view is too. Once the camera moves, a clip start larger than 5 cm drops to 5 cm, since it only made sense at the authored position.
* *The sun disc:* a `DistantLight` with a non-zero `angle` is also a disc in the sky that camera and BSDF rays can hit (MIS against its cone samples). So the sun is visible in the sky (when the dome is visible to the camera), mirrors, windows and still water reflect it, and sunlight refracted through water or solid glass lights what's behind (caustics, e.g. on a pool floor). Those caustics come only from BSDF rays finding a 0.5° disc, so they converge slowly. An `angle` of 0 stays a delta light that only NEE reaches.
* *MIS:* NEE and BSDF sampling are combined with the power heuristic at every non-delta vertex, including exact env and triangle-light pdfs on BSDF hits.
* *Smooth thin transmission:* treated as **null scattering**: direction, MIS pdf and the last scattering vertex are carried through the window. Sunlight reaching the room through NEE (any-hit transmittance) is therefore never double counted by BSDF paths.
* *Frosted sheets and NEE:* a shadow ray through a frosted sheet ignores the few degrees of blur the sheet adds. That approximation is used only for the receiver's wide lobes (diffuse, or GGX roughness ≥ 0.5): the NEE sample is weighted by those lobes' share of the BSDF pdf, and a BSDF sample from a wide lobe that then scatters through the sheet doesn't collect the lights behind it. Glossy lobes take the exact route through the sheet's own BSDF, so a polished floor still reflects the frosted glow. On a sunlit frosted screen this removed the fireflies behind it at the cost of a slightly sharper sun patch (≤ 16% locally, 0.1% overall).
* *Rough thin transmission:* the GGX reflection lobe mirrored through the sheet, weighted by (1 − F) and tinted by the base colour. It's a real (non-delta) scattering event with MIS, and NEE also samples lights on the far side of the sheet.
* *Solid transmission:* a dielectric. Smooth: Fresnel picks mirror reflection or Snell refraction. Rough: a GGX visible normal is sampled, then Fresnel reflection or microfacet refraction (Walter et al. 2007); `eta` comes from whether the ray hit the front face (entering) or back face (leaving); total internal reflection is included. Radiance is scaled by (n<sub>i</sub>/n<sub>t</sub>)² across each interface, which cancels when the ray leaves again. Solid pieces are opaque to shadow rays. Delta and refraction events have their own budget of 24 per path, so wine glasses and glass inside glass don't use up the diffuse bounce limit.
* Russian roulette starts at bounce 3. The firefly clamp only affects indirect contributions.

**Denoiser.** The OptiX denoiser runs with albedo and normal guides averaged over all jittered samples (taken from the first surface that is neither clear glass nor a mirror-like metal: through those the guides use the surface seen in / through them, tinted by their colour, so reflections and refractions keep their edges). On OptiX 9 the deprecated `OPTIX_DENOISER_MODEL_KIND_HDR` maps to `AOV`, which takes world-space normals. On OptiX 8.1 HDR is used with camera-space normals. If state plus scratch would not fit into free VRAM minus 512 MB, `optixUtilDenoiserInvokeTiled` runs automatically, with whole-image intensity and average colour.

**One sample per frame.** Each frame is a single 1 spp `optixLaunch`, then resolve, denoise and present, so the camera always responds within one sample's time and no launch gets near the Windows TDR watchdog's 2 s limit. Scripted renders (`--screenshot --exit`) denoise only the final image.

**Driver older than the toolkit.** If the driver rejects the newer OptiX-IR (for example toolkit 13.3 with a CUDA 13.2 driver), the renderer falls back to the embedded PTX. It lowers the PTX `.version` header to what the driver supports and prints a warning. Updating the driver removes the fallback.

**TinyUSDZ v0.9.1 workarounds**
* `cmake/PatchTinyUSDZ.cmake` edits the downloaded `crate-reader.cc` at configure time (idempotent). A prim and a property that share a name under the same parent no longer break `.usdc` loading with "Invalid path index". This happens with a PointInstancer's `rel prototypes` next to a `prototypes` scope, which is the layout Blender writes. If the expected code isn't found, for example after changing `TINYUSDZ_GIT_TAG`, configure prints a **warning** instead of failing silently.
* It also makes the `.usdc` reader reconstruct `RectLight` prims: its type dispatch lists the other UsdLux lights but not RectLight, so they were dropped with "unsupported prim type".
* In Tydra, a UsdPreviewSurface input with both a value and a connection now uses the connection, as USD does. Before, Tydra took the value: TinyUSDZ's `is_connection()` means "connected *and* no value". Blender writes `inputs:opacity = 1` *and* `inputs:opacity.connect = <…/Image_Texture.outputs:a>` for every alpha-textured material, so leaf cards and sheer curtains rendered opaque, and an inverted `1 − r` opacity mask was read as its fallback 0 (clear glass). If the connection doesn't lead to a UsdUVTexture (e.g. a primvar reader), the value is used as before.
* The same script adds a load-progress hook (`gpt_tinyusdz_progress_hook`, defined in `UsdLoader.cpp`) to `usdc-reader.cc` (each crate section, each rebuilt prim) and `tydra/render-data.cc` (each prim Tydra visits). Without it, parsing and the Tydra conversion are single calls of tens of seconds with no way to show what they are doing.
* In the loader, some `DomeLight` and `DistantLight` inputs are read from the prim's generic property table when TinyUSDZ doesn't map them (only their default values; animated values are ignored):
  * `DomeLight`: `inputs:texture:file`, `exposure`, `intensity`, `color`
  * `DistantLight`: `intensity`, `color`, `exposure`, `angle`
* PointInstancers are also read from the layer's PrimSpecs, and composition runs only when the file has composition arcs.

**Known limitations**
* `CylinderLight`, a `RectLight`'s `texture:file`, the `UsdLuxShapingAPI` focus and IES inputs (cones are supported) and light linking are not supported (the loader warns). Distant-light `normalize` is ignored: `intensity` is always irradiance, as Blender writes it.
* Textures always wrap (repeat) and have no mip-maps in the path tracer.
* Light through frosted glass reaching diffuse surfaces is not blurred (see *Frosted sheets and NEE*). Coloured solid glass is tinted per interface by its base colour (no volume absorption), and nested media (liquid inside a glass) assume air on the other side of each surface.
* For files that need composition (references, payloads, sublayers, variants), TinyUSDZ v0.9.1 drops PointInstancer prototypes.
* Only the first dome light is used.
* Sun caustics (through pool water, solid glass) are found only by BSDF rays, so they show as sparkly noise until many samples have accumulated. The firefly clamp doesn't apply to them, since they come after the first bounce off the floor.
* The tiled-denoiser path is selected automatically but was not triggered in testing (the test scene fits in VRAM).
