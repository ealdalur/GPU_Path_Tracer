#!/usr/bin/env python3
"""
Generates a small Blender-style test house for GPU Path Tracer:

    assets/test_house/house.usdc   (binary crate, Z-up, metersPerUnit = 1)
    assets/test_house/house.usda   (same stage, human readable)
    assets/test_house/textures/*   (sky.exr 32-bit float, PBR PNGs)

Contents: a room lit through a glass window by a UsdLuxDomeLight whose HDR sky has
an intense solar disc, an emissive ceiling panel, crates, a gold sphere and a table
holding two classic test scenes, each with its own small ceiling light and its
opening facing the back wall (away from the window):
  * the Cornell box (red/green walls, short + tall block)
  * Henrik Wann Jensen's photon-mapping box (mirror sphere + glass sphere)

Exercises: UsdPreviewSurface (+UsdUVTexture / UsdPrimvarReader_float2), sRGB and
raw textures, transmission (thin window pane, rough sheer curtain, sunlit frosted glass
screen, solid refracting sphere), clearcoat, metal, emissive meshes, identical meshes (BLAS de-duplication) and
a UsdGeomCamera.

Material conventions (same as the house exporter - nothing depends on prim names):
  * transmission = 1 - opacity for a uniform (scalar) opacity < 1, with ior/roughness
    setting the dielectric; the renderer decides thin vs solid from the mesh shape
    (open or flat => thin sheet, closed with volume => solid refraction)
  * a spatially varying opacity texture is alpha (cut-out if opacityThreshold > 0,
    stochastic straight-through otherwise)

Requirements:  pip install usd-core numpy
Usage:         python tools/make_test_scene.py [output_dir]
"""
import math
import os
import struct
import sys
import zlib

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

# ---------------------------------------------------------------------------
#  Minimal image writers (no external imaging library required)
# ---------------------------------------------------------------------------

def write_png(path, img):
    """img: HxW (grey) or HxWx3 / HxWx4 uint8."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    color_type = {1: 0, 3: 2, 4: 6}[ch]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def write_exr(path, rgb):
    """Uncompressed scan-line OpenEXR, 32-bit float B/G/R channels. rgb: HxWx3 float32 (row 0 = top)."""
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    h, w, _ = rgb.shape

    def attr(name, typ, data):
        return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(data)) + data

    chlist = b""
    for c in ("B", "G", "R"):  # channels must be sorted alphabetically
        chlist += c.encode() + b"\0" + struct.pack("<iB3xii", 2, 0, 1, 1)  # FLOAT, pLinear=0, sampling 1x1
    chlist += b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = struct.pack("<ii", 20000630, 2)
    header += attr("channels", "chlist", chlist)
    header += attr("compression", "compression", struct.pack("<B", 0))
    header += attr("dataWindow", "box2i", box)
    header += attr("displayWindow", "box2i", box)
    header += attr("lineOrder", "lineOrder", struct.pack("<B", 0))
    header += attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    header += attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header += b"\0"

    line_bytes = w * 4 * 3
    first = len(header) + 8 * h
    offsets = b"".join(struct.pack("<Q", first + y * (8 + line_bytes)) for y in range(h))
    with open(path, "wb") as f:
        f.write(header)
        f.write(offsets)
        for y in range(h):
            f.write(struct.pack("<ii", y, line_bytes))
            for c in (2, 1, 0):
                f.write(rgb[y, :, c].tobytes())


# ---------------------------------------------------------------------------
#  Textures
# ---------------------------------------------------------------------------

def make_sky(w, h, sun_dir_local, sun_radiance=1.2e4, sun_radius_deg=0.5):
    """Equirect sky in dome-local space (USD/Storm convention: +Y up, u=0.5 -> +Z, u=0.25 -> +X)."""
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    phi = u * 2.0 * math.pi - 0.5 * math.pi
    theta = v * math.pi
    st, ct = np.sin(theta)[:, None], np.cos(theta)[:, None]
    d = np.stack([st * np.cos(phi)[None, :], np.broadcast_to(ct, (h, w)), st * np.sin(phi)[None, :]], axis=-1)

    s = np.array(sun_dir_local, dtype=np.float64)
    s /= np.linalg.norm(s)
    mu = np.clip(d @ s, -1.0, 1.0)
    up = d[..., 1]

    zenith = np.array([0.030, 0.060, 0.140])
    horizon = np.array([0.120, 0.130, 0.150])
    t = np.clip(1.0 - up, 0.0, 1.0) ** 4
    sky = zenith * (1 - t[..., None]) + horizon * t[..., None]
    sky += np.array([0.20, 0.17, 0.12])[None, None, :] * (np.maximum(mu, 0.0) ** 48)[..., None]  # Mie glow
    ground = np.array([0.030, 0.026, 0.022])
    blend = np.clip(-up * 8.0, 0.0, 1.0)[..., None]
    img = sky * (1 - blend) + ground * blend
    disc = mu > math.cos(math.radians(sun_radius_deg))
    img[disc] = np.array([1.0, 0.95, 0.88]) * sun_radiance
    return img.astype(np.float32)


def make_floor_albedo(n=512):
    y, x = np.mgrid[0:n, 0:n] / n
    plank = np.floor(y * 6.0)
    rng = np.random.default_rng(7)
    tint = rng.uniform(0.75, 1.15, size=8)[plank.astype(int) % 8]
    grain = 0.5 + 0.5 * np.sin((x * 40.0 + plank * 3.7) + 3.0 * np.sin(y * 25.0 + plank))
    base = np.array([0.55, 0.36, 0.20])
    col = base[None, None, :] * (0.75 + 0.25 * grain[..., None]) * tint[..., None]
    gap = (np.abs((y * 6.0) % 1.0) < 0.025)
    col[gap] *= 0.25
    srgb = np.where(col <= 0.0031308, col * 12.92, 1.055 * np.power(np.clip(col, 0, 1), 1 / 2.4) - 0.055)
    return (np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def make_roughness(n=256):
    y, x = np.mgrid[0:n, 0:n] / n
    r = 0.45 + 0.2 * np.sin(x * 30.0) * np.sin(y * 17.0)
    return (np.clip(r, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
#  USD helpers
# ---------------------------------------------------------------------------

def box_mesh(stage, path, lo, hi, uv_scale=1.0):
    """Axis-aligned box with per-face vertices (flat normals) and world-size UVs."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    c, e = (lo + hi) / 2.0, (hi - lo) / 2.0
    faces = [  # (normal, tangent u, tangent v)
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
        ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0)),
    ]
    pts, nrm, uvs, idx = [], [], [], []
    for n, tu, tv in faces:
        n, tu, tv = np.array(n, float), np.array(tu, float), np.array(tv, float)
        center = c + n * np.abs(e @ n)
        su, sv = abs(e @ tu), abs(e @ tv)
        base = len(pts)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = center + tu * su * a + tv * sv * b
            pts.append(Gf.Vec3f(*p))
            nrm.append(Gf.Vec3f(*n))
            uvs.append(Gf.Vec2f(float(p @ tu) * uv_scale, float(p @ tv) * uv_scale))
        idx += [base, base + 1, base + 2, base + 3]
    return make_mesh(stage, path, pts, nrm, uvs, [4] * 6, idx)


def sphere_mesh(stage, path, radius, center, seg=48, rings=24):
    pts, nrm, uvs, counts, idx = [], [], [], [], []
    for r in range(rings + 1):
        th = math.pi * r / rings
        for s in range(seg + 1):
            ph = 2 * math.pi * s / seg
            n = (math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th))
            pts.append(Gf.Vec3f(*(center[i] + radius * n[i] for i in range(3))))
            nrm.append(Gf.Vec3f(*n))
            uvs.append(Gf.Vec2f(s / seg, 1.0 - r / rings))
    for r in range(rings):
        for s in range(seg):
            a = r * (seg + 1) + s
            b = a + seg + 1
            counts.append(4)
            idx += [a, b, b + 1, a + 1]
    return make_mesh(stage, path, pts, nrm, uvs, counts, idx)


def make_mesh(stage, path, pts, nrm, uvs, counts, idx):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray(pts))
    m.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    m.CreateNormalsAttr(Vt.Vec3fArray(nrm))
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray(uvs))
    arr = np.array([[p[0], p[1], p[2]] for p in pts])
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*arr.min(0)), Gf.Vec3f(*arr.max(0))]))
    return m


def texture_node(stage, mat_path, name, file, color_space, reader, output, output_type):
    t = UsdShade.Shader.Define(stage, f"{mat_path}/{name}")
    t.CreateIdAttr("UsdUVTexture")
    t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
    t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
    t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    t.CreateOutput(output, output_type)
    return t


def material(stage, path, base=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, ior=1.5, opacity=1.0, threshold=0.0,
             emissive=None, clearcoat=0.0, cc_rough=0.03, base_tex=None, rough_tex=None, opacity_tex=None):
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, f"{path}/Principled_BSDF")
    pbr.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    I = lambda n, t: pbr.CreateInput(n, t)
    reader = None
    if base_tex or rough_tex or opacity_tex:
        reader = UsdShade.Shader.Define(stage, f"{path}/uvmap")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    if base_tex:
        t = texture_node(stage, path, "BaseColorTex", base_tex, "sRGB", reader, "rgb", Sdf.ValueTypeNames.Float3)
        I("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(t.ConnectableAPI(), "rgb")
    else:
        I("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*base))
    if rough_tex:
        t = texture_node(stage, path, "RoughnessTex", rough_tex, "raw", reader, "r", Sdf.ValueTypeNames.Float)
        I("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(t.ConnectableAPI(), "r")
    else:
        I("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    if opacity_tex:
        t = texture_node(stage, path, "OpacityTex", opacity_tex, "raw", reader, "r", Sdf.ValueTypeNames.Float)
        I("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(t.ConnectableAPI(), "r")
    else:
        I("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    I("opacityThreshold", Sdf.ValueTypeNames.Float).Set(threshold)
    I("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    I("ior", Sdf.ValueTypeNames.Float).Set(ior)
    I("clearcoat", Sdf.ValueTypeNames.Float).Set(clearcoat)
    I("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(cc_rough)
    I("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(emissive or (0, 0, 0))))
    return mat


def bind(prim_schema, mat):
    UsdShade.MaterialBindingAPI.Apply(prim_schema.GetPrim()).Bind(mat)


def xform(stage, path, translate=(0, 0, 0), rotate_xyz=(0, 0, 0), scale=None):
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if any(rotate_xyz):
        x.AddRotateXYZOp().Set(Gf.Vec3f(*rotate_xyz))
    if scale:
        x.AddScaleOp().Set(Gf.Vec3f(*scale))
    return x


# ---------------------------------------------------------------------------
def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "assets", "test_house")
    out = os.path.abspath(out)
    tex_dir = os.path.join(out, "textures")
    os.makedirs(tex_dir, exist_ok=True)

    # Sun: elevation 30 deg, coming in through the east (+X) window, slightly from -Y.
    elev, azim = math.radians(30.0), math.radians(18.0)
    sun_world = (math.cos(elev) * math.cos(azim), -math.cos(elev) * math.sin(azim), math.sin(elev))  # Z-up world
    # Dome has rotateX(90): local (x, y, z) -> world (x, -z, y)  =>  local = (wx, wz, -wy)
    sun_local = (sun_world[0], sun_world[2], -sun_world[1])
    print("writing textures ...")
    write_exr(os.path.join(tex_dir, "sky.exr"), make_sky(2048, 1024, sun_local))
    write_png(os.path.join(tex_dir, "floor_albedo.png"), make_floor_albedo())
    write_png(os.path.join(tex_dir, "floor_roughness.png"), make_roughness())

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())

    M = "/root/_materials"
    UsdGeom.Scope.Define(stage, M)
    m_floor = material(stage, f"{M}/Floor", base_tex="./textures/floor_albedo.png", rough_tex="./textures/floor_roughness.png")
    m_wall = material(stage, f"{M}/WallPaint", base=(0.80, 0.78, 0.74), rough=0.85)
    m_ceiling = material(stage, f"{M}/Ceiling", base=(0.85, 0.85, 0.85), rough=0.9)
    m_glass = material(stage, f"{M}/WindowGlass", base=(0.95, 0.98, 0.97), rough=0.0, ior=1.52, opacity=0.04)
    m_sheer = material(stage, f"{M}/SheerLinen", base=(0.93, 0.88, 0.78), rough=0.95, ior=1.5, opacity=0.45)
    m_frosted = material(stage, f"{M}/FrostedScreen", base=(0.95, 0.97, 0.97), rough=0.35, ior=1.5, opacity=0.05)
    m_crate = material(stage, f"{M}/CrateWood", base=(0.45, 0.30, 0.16), rough=0.6)
    m_gold = material(stage, f"{M}/Gold", base=(1.0, 0.78, 0.34), metal=1.0, rough=0.22)
    m_lamp = material(stage, f"{M}/LampPanel", base=(1, 1, 1), emissive=(3.0, 2.7, 2.3))
    m_table = material(stage, f"{M}/TableWood", base=(0.32, 0.19, 0.09), rough=0.35, clearcoat=0.6, cc_rough=0.05)
    # Classic Cornell box reflectances and light emission (as in the Mitsuba / PBRT scenes)
    m_cb_white = material(stage, f"{M}/CornellWhite", base=(0.73, 0.73, 0.73), rough=1.0)
    m_cb_red = material(stage, f"{M}/CornellRed", base=(0.63, 0.065, 0.05), rough=1.0)
    m_cb_green = material(stage, f"{M}/CornellGreen", base=(0.14, 0.45, 0.091), rough=1.0)
    m_cb_light = material(stage, f"{M}/CornellLight", base=(0.78, 0.78, 0.78), emissive=(17.0, 12.0, 4.0))
    m_mirror = material(stage, f"{M}/MirrorChrome", base=(0.95, 0.95, 0.95), metal=1.0, rough=0.0)
    m_sphere_glass = material(stage, f"{M}/SphereGlass", base=(1.0, 1.0, 1.0), rough=0.0, ior=1.5, opacity=0.0)

    # ---- Room shell (interior x[-3,3] y[-4,4] z[0,3]) --------------------------------
    G = "/root/house"
    UsdGeom.Xform.Define(stage, G)
    bind(box_mesh(stage, f"{G}/floor", (-3.2, -4.2, -0.1), (3.2, 4.2, 0.0), uv_scale=0.5), m_floor)
    bind(box_mesh(stage, f"{G}/ceiling", (-3.2, -4.2, 3.0), (3.2, 4.2, 3.2)), m_ceiling)
    bind(box_mesh(stage, f"{G}/wall_west", (-3.2, -4.2, 0.0), (-3.0, 4.2, 3.0)), m_wall)
    bind(box_mesh(stage, f"{G}/wall_north", (-3.0, 4.0, 0.0), (3.0, 4.2, 3.0)), m_wall)
    bind(box_mesh(stage, f"{G}/wall_south", (-3.0, -4.2, 0.0), (3.0, -4.0, 3.0)), m_wall)
    # East wall with a window opening y[-1.5,1.5] z[0.8,2.4]
    bind(box_mesh(stage, f"{G}/wall_east_low", (3.0, -4.2, 0.0), (3.2, 4.2, 0.8)), m_wall)
    bind(box_mesh(stage, f"{G}/wall_east_high", (3.0, -4.2, 2.4), (3.2, 4.2, 3.0)), m_wall)
    bind(box_mesh(stage, f"{G}/wall_east_left", (3.0, -4.2, 0.8), (3.2, -1.5, 2.4)), m_wall)
    bind(box_mesh(stage, f"{G}/wall_east_right", (3.0, 1.5, 0.8), (3.2, 4.2, 2.4)), m_wall)
    bind(box_mesh(stage, f"{G}/window_glass", (3.09, -1.5, 0.8), (3.11, 1.5, 2.4)), m_glass)
    # Sheer curtain over the left part of the window: an open single-sided sheet, so it
    # becomes thin rough transmission (sunlight diffuses through it into the room).
    cx, cy0, cy1, cz0, cz1 = 2.95, 0.55, 1.6, 0.7, 2.5
    bind(make_mesh(stage, f"{G}/sheer_curtain",
                   [Gf.Vec3f(cx, cy0, cz0), Gf.Vec3f(cx, cy1, cz0), Gf.Vec3f(cx, cy1, cz1), Gf.Vec3f(cx, cy0, cz1)],
                   [Gf.Vec3f(-1, 0, 0)] * 4, [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)],
                   [4], [0, 3, 2, 1]), m_sheer)
    # Free-standing frosted glass screen (a closed 1 cm box => one pane) in the sun beam:
    # sunlight crosses it and lands on the floor behind it as a soft patch.
    bind(box_mesh(stage, f"{G}/frosted_screen", (2.30, -1.40, 0.0), (2.31, -0.50, 1.60)), m_frosted)

    # ---- Furniture ------------------------------------------------------------------
    F = "/root/furniture"
    UsdGeom.Xform.Define(stage, F)
    crate_spots = [(-1.8, -2.5, 0), (-1.1, -2.6, 0), (-1.5, -2.55, 0.6), (1.2, 2.8, 0), (-2.2, 2.6, 0)]
    for i, (x, y, z) in enumerate(crate_spots):
        xf = xform(stage, f"{F}/crate_{i}", translate=(x, y, z), rotate_xyz=(0, 0, 15.0 * i))
        # identical local geometry => one shared BLAS (like Blender linked duplicates)
        bind(box_mesh(stage, f"{F}/crate_{i}/mesh", (-0.3, -0.3, 0.0), (0.3, 0.3, 0.6)), m_crate)
    bind(sphere_mesh(stage, f"{F}/gold_sphere", 0.45, (0.6, -0.8, 0.45)), m_gold)
    bind(box_mesh(stage, f"{F}/lamp_panel", (-1.0, -0.5, 2.96), (0.0, 0.5, 2.99)), m_lamp)

    # ---- Table (centre of the room, towards the back wall opposite the window) ---------
    T = f"{F}/table"
    xform(stage, T, translate=(-1.2, 0.0, 0.0))
    top_lo, top_hi = (-0.40, -0.85, 0.71), (0.40, 0.85, 0.75)
    bind(box_mesh(stage, f"{T}/top", top_lo, top_hi, uv_scale=1.0), m_table)
    for i, (lx, ly) in enumerate([(-0.34, -0.79), (0.34, -0.79), (-0.34, 0.79), (0.34, 0.79)]):
        # identical legs => one shared BLAS
        xform(stage, f"{T}/leg_{i}", translate=(lx, ly, 0.0))
        bind(box_mesh(stage, f"{T}/leg_{i}/mesh", (-0.03, -0.03, 0.0), (0.03, 0.03, 0.71)), m_table)

    # ---- Cornell box + Jensen's photon-mapping box on the table ---------------------------
    # Real Cornell-box size: 0.555 m interior.  Box-local frame: the open side is at x = 0
    # and faces -X (away from the window, towards the back wall); the back wall is at x = D;
    # +Y is "left" and -Y is "right" when looking into the box through the opening.
    D = W = H = 0.555
    t = 0.01          # wall thickness
    table_top = top_hi[2]

    def cornell_shell(root):
        """Walls + ceiling light shared by both boxes (identical local geometry => shared BLAS)."""
        bind(box_mesh(stage, f"{root}/floor", (0.0, -W / 2 - t, -t), (D + t, W / 2 + t, 0.0)), m_cb_white)
        bind(box_mesh(stage, f"{root}/ceiling", (0.0, -W / 2 - t, H), (D + t, W / 2 + t, H + t)), m_cb_white)
        bind(box_mesh(stage, f"{root}/back_wall", (D, -W / 2, 0.0), (D + t, W / 2, H)), m_cb_white)
        bind(box_mesh(stage, f"{root}/left_wall_red", (0.0, W / 2, 0.0), (D, W / 2 + t, H)), m_cb_red)
        bind(box_mesh(stage, f"{root}/right_wall_green", (0.0, -W / 2 - t, 0.0), (D, -W / 2, H)), m_cb_green)
        # 13 x 10.5 cm area light just below the ceiling, centred (classic 130 x 105 mm)
        bind(box_mesh(stage, f"{root}/light", (D / 2 - 0.065, -0.0525, H - 0.002), (D / 2 + 0.065, 0.0525, H - 0.0005)),
             m_cb_light)

    def place_box(path, y_center):
        # Opening edge 0.08 m in from the table's back-wall-side edge; floor slab rests on the table.
        return xform(stage, path, translate=(-1.2 + top_lo[0] + 0.08, y_center, table_top + t))

    gap = 0.10
    y_offset = (W + 2 * t + gap) / 2.0   # boxes side by side along the table, not touching

    # Classic Cornell box: short block front-right, tall block back-left, both rotated.
    CB = f"{F}/cornell_box"
    place_box(CB, -y_offset)
    cornell_shell(CB)
    xform(stage, f"{CB}/short_block", translate=(0.19, -0.12, 0.0), rotate_xyz=(0, 0, -17.0))
    bind(box_mesh(stage, f"{CB}/short_block/mesh", (-0.0825, -0.0825, 0.0), (0.0825, 0.0825, 0.165)), m_cb_white)
    xform(stage, f"{CB}/tall_block", translate=(0.37, 0.12, 0.0), rotate_xyz=(0, 0, 17.0))
    bind(box_mesh(stage, f"{CB}/tall_block/mesh", (-0.0825, -0.0825, 0.0), (0.0825, 0.0825, 0.33)), m_cb_white)

    # Henrik Wann Jensen's box: mirror sphere back-left, glass sphere front-right.
    JB = f"{F}/jensen_box"
    place_box(JB, +y_offset)
    cornell_shell(JB)
    r = 0.1
    bind(sphere_mesh(stage, f"{JB}/mirror_sphere", r, (0.37, 0.12, r)), m_mirror)
    bind(sphere_mesh(stage, f"{JB}/glass_sphere", r, (0.19, -0.12, r)), m_sphere_glass)

    # ---- Camera -------------------------------------------------------------------------
    cam = UsdGeom.Camera.Define(stage, "/root/Camera")
    eye, target = Gf.Vec3d(-2.6, -3.3, 1.55), Gf.Vec3d(2.0, 0.6, 1.15)
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
    cam.AddTransformOp().Set(view.GetInverse())
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))

    # ---- Dome light ------------------------------------------------------------------------
    dome = UsdLux.DomeLight.Define(stage, "/root/env_light")
    dome.CreateTextureFileAttr("./textures/sky.exr")
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    dome.CreateIntensityAttr(1.0)
    dome.CreateExposureAttr(0.0)
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set(Gf.Vec3f(90.0, 0.0, 0.0))

    usdc = os.path.join(out, "house.usdc")
    usda = os.path.join(out, "house.usda")
    stage.GetRootLayer().Export(usdc)
    stage.GetRootLayer().Export(usda)
    check = Usd.Stage.Open(usdc)
    meshes = [p for p in check.Traverse() if p.IsA(UsdGeom.Mesh)]
    print(f"wrote {usdc} ({len(meshes)} meshes) and {usda}")


if __name__ == "__main__":
    main()
