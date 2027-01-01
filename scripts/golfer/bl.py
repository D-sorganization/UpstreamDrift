"""Headless Cycles golfer renderer. Pass WORK_DIR KEY keys|full SAMPLES [PART/COUNT]."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

arg = sys.argv[sys.argv.index("--") + 1 :]
WORK_DIR = Path(arg.pop(0)).resolve()
KEY, mode, spp = arg[0], arg[1], int(arg[2])
PART = [int(q) for q in (arg[3] if len(arg) > 3 else "0/1").split("/")]
TLJ = json.loads((WORK_DIR / f"tl_{KEY}.json").read_text())
RB = 0.021335

rng = np.random.default_rng(5)
random.seed(5)
t0 = time.time()

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
D = bpy.data


def coll(name: str, hide: bool = False):
    """Create a scene collection, optionally excluded from the view layer."""
    c = D.collections.new(name)
    sc.collection.children.link(c)
    if hide:
        c.hide_render = False
        bpy.context.view_layer.layer_collection.children[name].exclude = True
    return c


def mesh(name: str, v, f, mat=None, smooth: bool = True, link=None):
    """Create a mesh object from vertex and face arrays."""
    me = D.meshes.new(name)
    v = np.asarray(v, np.float32)
    f = np.asarray(f, np.int32)
    k = f.shape[1]
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, k, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(len(f), smooth))
    me.validate()
    o = D.objects.new(name, me)
    (link or sc.collection).objects.link(o)
    if mat:
        me.materials.append(mat)
    return o


class NT:
    """Small builder for Blender shader node trees."""

    def __init__(self, mat):
        """Enable nodes on ``mat`` and clear its node tree."""
        mat.use_nodes = True
        self.t = mat.node_tree
        self.t.nodes.clear()

    def n(self, typ: str, inp=None, **kw):
        """Add a node, setting properties and linking or assigning inputs."""
        inp = inp or {}
        x = self.t.nodes.new(typ)
        for k, v in kw.items():
            setattr(x, k, v)
        for k, v in inp.items():
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, x.inputs[k])
            else:
                x.inputs[k].default_value = v
        return x

    def math(self, op: str, a, b=0.0, clamp: bool = False):
        """Add a math node and return its output socket."""
        return self.n(
            "ShaderNodeMath", {0: a, 1: b}, operation=op, use_clamp=clamp
        ).outputs[0]

    def mix(self, f, a, b, blend: str = "MIX"):
        """Add an RGBA mix node and return its result socket."""
        x = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for i, v in ((0, f), (6, a), (7, b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, x.inputs[i])
            else:
                x.inputs[i].default_value = v
        return x.outputs[2]


HAZE = (0.55, 0.68, 0.84, 1)


def finish(N: NT, shader, haze: float = 6000.0):
    """Apply distance haze to ``shader`` and wire the material output."""
    cam = N.n("ShaderNodeCameraData").outputs["View Distance"]
    lp = N.n("ShaderNodeLightPath").outputs["Is Camera Ray"]
    f = N.math(
        "SUBTRACT", 1.0, N.math("EXPONENT", N.math("MULTIPLY", cam, -1.0 / haze))
    )
    f = N.math("MULTIPLY", f, lp)
    em = N.n("ShaderNodeEmission", {0: HAZE, 1: 0.6})
    m = N.n("ShaderNodeMixShader", {0: f, 1: shader, 2: em.outputs[0]})
    N.n("ShaderNodeOutputMaterial", {0: m.outputs[0]})


def simple(
    name: str,
    col,
    rough: float = 0.6,
    metal: float = 0.0,
    spec: float = 0.4,
    sss: float = 0.0,
    bump=None,
    coat: float = 0.0,
):
    """Create a Principled BSDF material."""
    m = D.materials.new(name)
    N = NT(m)
    d = {
        "Base Color": (*col, 1),
        "Roughness": rough,
        "Metallic": metal,
        "Specular IOR Level": spec,
        "Coat Weight": coat,
        "Coat Roughness": 0.08,
    }
    if sss:
        d.update(
            {
                "Subsurface Weight": sss,
                "Subsurface Radius": (1.0, 0.35, 0.2),
                "Subsurface Scale": 0.008,
            }
        )
    if bump:
        t = N.n(
            "ShaderNodeTexNoise",
            {
                "Scale": bump[0],
                "Detail": 4.0,
                "Vector": N.n("ShaderNodeTexCoord").outputs["Object"],
            },
        )
        d["Normal"] = N.n(
            "ShaderNodeBump",
            {"Height": t.outputs[0], "Strength": bump[1], "Distance": 0.002},
        ).outputs[0]
    b = N.n("ShaderNodeBsdfPrincipled", d)
    N.n("ShaderNodeOutputMaterial", {0: b.outputs[0]})
    return m


# ---------- Parkland course maps
TX, NX, NY = 0.125, 2048, 4096
X = (np.arange(NX) + 0.5) * TX - 128
Y = (np.arange(NY) + 0.5) * TX - 410
XX, YY = np.meshgrid(X.astype(np.float32), Y.astype(np.float32))


def noise(scale, seed, octv=3):
    """Return a seeded multi-octave value noise map over the course."""
    r = np.random.default_rng(seed)
    o = np.zeros((NY, NX), np.float32)
    a = 1.0
    for k in range(octv):
        s = scale / 2**k
        gx, gy = int(256 / s) + 4, int(512 / s) + 4
        g = r.standard_normal((gy, gx)).astype(np.float32)
        u = (XX + 128) / s + 1
        v = (YY + 410) / s + 1
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        fu = fu * fu * (3 - 2 * fu)
        fv = fv * fv * (3 - 2 * fv)
        o += a * (
            (g[j, i] * (1 - fu) + g[j, i + 1] * fu) * (1 - fv)
            + (g[j + 1, i] * (1 - fu) + g[j + 1, i + 1] * fu) * fv
        )
        a *= 0.5
    return o


def sst(x):
    """Clamp ``x`` to [0, 1] and apply the smoothstep polynomial."""
    return np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


n1, n2, nf = noise(40, 1), noise(6, 2), noise(0.5, 3)
half = 16.5 + 2.2 * np.sin(-YY / 46.0) * sst(-YY / 60) + 0.9 * n1 * sst(-YY / 40)
fw = (
    sst((half - np.abs(XX)) / 0.35 + 0.5)
    * sst((YY + 296) / 1.0 + 0.5)
    * sst((24 - YY) / 1.0)
)
GC = (3.0, -322.0)
gr = np.hypot((XX - GC[0]) / 15, (YY - GC[1]) / 12.5) + 0.05 * n1
green = sst((1 - gr) * 24 + 0.5)
apron = sst((1.22 - gr) * 20 + 0.5)
B = [
    (-22.5, -196, 5.8, 9.5, 0.3),
    (24.0, -222, 6.5, 10.5, -0.25),
    (-24, -262, 5.2, 8.0, -0.2),
    (22.5, -150, 4.8, 7.5, 0.15),
    (-17, -318, 4.6, 7.5, 0.2),
    (22, -328, 4.6, 7, -0.3),
]
bk = np.full_like(XX, 9.0)
for bx, by, ra, rb, an in B:
    u = (XX - bx) * math.cos(an) + (YY - by) * math.sin(an)
    v = -(XX - bx) * math.sin(an) + (YY - by) * math.cos(an)
    bk = np.minimum(
        bk, np.hypot(u / ra, v / rb) + 0.10 * np.sin(3 * np.arctan2(v, u) + bx)
    )
sand = sst((1 - bk) * 14 + 0.5)
lip = np.exp(-(((bk - 1.08) / 0.10) ** 2))
semi = (
    sst((half + 2.6 - np.abs(XX)) / 0.5 + 0.5)
    * sst((YY + 300) / 1.0)
    * sst((27 - YY) / 1.0)
)


def col(c_):
    """Return an RGB triple as a float32 array."""
    return np.array(c_, np.float32)


stripe = sst(0.5 + (np.abs(((XX + 200.0) / 8.2) % 1 - 0.5) - 0.25) * 30)
cross = sst(0.5 + (np.abs(((YY + 200 * 8) / 16.4) % 1 - 0.5) - 0.25) * 60)
fa, fb = col((0.105, 0.235, 0.040)), col((0.066, 0.165, 0.027))
cf = fa * stripe[..., None] + fb * (1 - stripe[..., None])
cf *= (1 - 0.10 * cross)[..., None]
rough = (
    col((0.036, 0.088, 0.016)) * (1 + 0.16 * n1 + 0.12 * n2)[..., None]
    + col((0.020, 0.012, 0.002)) * np.clip(n2, 0, 2)[..., None] * 0.35
)
cs = col((0.056, 0.135, 0.023))
c = rough


def mix_c(a, b, k):
    """Blend colour maps ``a`` and ``b`` by the weight map ``k``."""
    return a * (1 - k[..., None]) + b * k[..., None]


c = mix_c(c, np.broadcast_to(cs, c.shape), semi)
c = mix_c(c, cf, fw)
c = mix_c(c, np.broadcast_to(col((0.085, 0.20, 0.036)), c.shape), apron)
gs = sst(0.5 + (np.abs(((XX + YY * 0.35 + 300) / 3.2) % 1 - 0.5) - 0.25) * 24)
c = mix_c(
    c,
    col((0.135, 0.30, 0.062)) * gs[..., None]
    + col((0.105, 0.25, 0.050)) * (1 - gs[..., None]),
    green,
)
c = c * (1 + 0.05 * n2 + 0.05 * nf)[..., None]
c = mix_c(c, col((0.030, 0.080, 0.014)) * np.ones_like(c), lip * (1 - sand) * 0.6)
c = mix_c(c, col((0.74, 0.63, 0.44)) * (1 + 0.05 * nf)[..., None], sand)
c = np.clip(c, 0, 1)


def image(name, a):
    """Pack an RGB map into a non-colour float image."""
    im = D.images.new(name, NX, NY, float_buffer=True, is_data=True)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(
        np.concatenate([a, np.ones((NY, NX, 1), np.float32)], 2)
        .astype(np.float32)
        .ravel()
    )
    im.update()
    return im


IMG = image("course", c)
K = np.stack([np.maximum(fw, np.maximum(green, apron)), sand, semi], 2)
IMK = image("mask", K)
out_h = sst((np.abs(XX) - 24) / 30)
H_map = np.maximum(
    out_h * (1.5 + 1.3 * n1 + 0.25 * n2) + sst((np.abs(XX) - 60) / 60) * 5, 0
)
H_map += lip * (1 - sand) * 0.45 * sst((np.abs(XX) - 15) / 3) - sand * 1.0 * sst(
    (1 - bk) / 0.35
)
H_map += sst((-YY - 296) / 14) * sst((YY + 400) / 40) * 0.9 * sst(1.6 - gr)


def uvnode(N):
    """Return course-map UV and world position sockets."""
    p = N.n("ShaderNodeNewGeometry").outputs["Position"]
    m = N.n(
        "ShaderNodeVectorMath",
        {0: p, 1: (1 / 256.0, 1 / 512.0, 0)},
        operation="MULTIPLY",
    )
    return N.n(
        "ShaderNodeVectorMath",
        {0: m.outputs[0], 1: (0.5, 410 / 512.0, 0)},
        operation="ADD",
    ).outputs[0], p


def tex(N, im, uv):
    """Add a course-map image texture node."""
    return N.n(
        "ShaderNodeTexImage",
        {0: uv},
        image=im,
        extension="EXTEND",
        interpolation="Cubic",
    )


gm = D.materials.new("ground")
N = NT(gm)
uv, pos = uvnode(N)
t = tex(N, IMG, uv).outputs[0]
k = N.n("ShaderNodeSeparateColor", {0: tex(N, IMK, uv).outputs[0]})
fine = N.n(
    "ShaderNodeTexNoise",
    {"Vector": pos, "Scale": 55.0, "Detail": 5.0, "Roughness": 0.75},
).outputs[0]
mid = N.n(
    "ShaderNodeTexNoise", {"Vector": pos, "Scale": 3.5, "Detail": 6.0, "Roughness": 0.7}
).outputs[0]
g = N.math(
    "ADD",
    N.math("ADD", N.math("MULTIPLY", fine, 1.1), N.math("MULTIPLY", mid, 0.8)),
    0.05,
)
cc = N.mix(
    1.0, t, N.n("ShaderNodeCombineColor", {0: g, 1: g, 2: g}).outputs[0], "MULTIPLY"
)
bs = N.math("SUBTRACT", 1.15, N.math("MULTIPLY", k.outputs[0], 0.75))
bump = N.n(
    "ShaderNodeBump",
    {
        "Height": N.math("ADD", fine, mid),
        "Strength": 0.55,
        "Distance": N.math("MULTIPLY", bs, 0.05),
    },
).outputs[0]
b = N.n(
    "ShaderNodeBsdfPrincipled",
    {
        "Base Color": cc,
        "Roughness": 0.85,
        "Specular IOR Level": 0.15,
        "Normal": bump,
        "Sheen Weight": 0.15,
    },
)
finish(N, b.outputs[0])
st = 6
h_sub = H_map[::st, ::st]
xs, ys = X[::st], Y[::st]
gx, gy = np.meshgrid(xs, ys)
nyg, nxg = h_sub.shape
V_g = np.stack([gx, gy, h_sub], 2).reshape(-1, 3)
ii = np.arange(nyg * nxg).reshape(nyg, nxg)
Fq = np.stack([ii[:-1, :-1], ii[:-1, 1:], ii[1:, 1:], ii[1:, :-1]], 2).reshape(-1, 4)
mesh("Ground", V_g, Fq, gm)


def hz(x, y):
    """Return ground height at course position ``(x, y)``."""
    i = int(np.clip((x + 128) / TX, 0, NX - 1))
    j = int(np.clip((y + 410) / TX, 0, NY - 1))
    return float(H_map[j, i])


fm = D.materials.new("far")
N = NT(fm)
b = N.n(
    "ShaderNodeBsdfPrincipled",
    {"Base Color": (0.034, 0.080, 0.017, 1), "Roughness": 0.95},
)
finish(N, b.outputs[0])
mesh(
    "Far",
    [
        (-3000, -3000, -1.6),
        (3000, -3000, -1.6),
        (3000, 3000, -1.6),
        (-3000, 3000, -1.6),
    ],
    [(0, 1, 2, 3)],
    fm,
)


def blademat(name, gain, tip):
    """Create a translucent grass blade material."""
    m = D.materials.new(name)
    N = NT(m)
    uv, pos = uvnode(N)
    t = tex(N, IMG, uv).outputs[0]
    r = N.n(
        "ShaderNodeTexNoise", {"Vector": pos, "Scale": 220.0, "Detail": 1.0}
    ).outputs[0]
    g = N.math("ADD", N.math("MULTIPLY", r, 1.5 * gain), 0.35 * gain)
    c_ = N.mix(
        1.0,
        t,
        N.n(
            "ShaderNodeCombineColor", {0: N.math("MULTIPLY", g, tip), 1: g, 2: g}
        ).outputs[0],
        "MULTIPLY",
    )
    d = N.n(
        "ShaderNodeBsdfPrincipled",
        {"Base Color": c_, "Roughness": 0.55, "Specular IOR Level": 0.25},
    )
    tr = N.n("ShaderNodeBsdfTranslucent", {0: c_})
    mx = N.n("ShaderNodeMixShader", {0: 0.35, 1: d.outputs[0], 2: tr.outputs[0]})
    finish(N, mx.outputs[0])
    return m


def patch(name, size, nb, hgt, wid, mat, link):
    """Create a randomized patch of grass blades."""
    p = rng.uniform(-size / 2, size / 2, (nb, 2))
    a = rng.uniform(0, 2 * np.pi, nb)
    h = hgt * rng.uniform(0.55, 1.15, nb)
    label = h * rng.uniform(0.15, 0.75, nb)
    la = rng.uniform(0, 2 * np.pi, nb)
    dx = (
        np.stack([np.cos(a), np.sin(a)], 1)
        * wid
        * rng.uniform(0.7, 1.2, nb)[:, None]
        / 2
    )
    L = np.stack([np.cos(la), np.sin(la)], 1) * label[:, None]
    z = np.zeros(nb)
    v = np.stack(
        [
            np.c_[p - dx, z],
            np.c_[p + dx, z],
            np.c_[p + dx * 0.8 + L * 0.35, h * 0.6],
            np.c_[p - dx * 0.8 + L * 0.35, h * 0.6],
            np.c_[p + L, h],
        ],
        1,
    ).reshape(-1, 3)
    q = np.arange(nb)[:, None] * 5
    f = np.concatenate([q + [0, 1, 2], q + [0, 2, 3], q + [3, 2, 4]])
    return mesh(name, v, f, mat, False, link)


def slope(x, y):
    """Return the ground tilt angles at ``(x, y)``."""
    return math.atan2(hz(x, y + 1) - hz(x, y - 1), 2), -math.atan2(
        hz(x + 1, y) - hz(x - 1, y), 2
    )


def inst(o, loc, rot=0, scale=1.0, link=None):
    """Link a transformed instance sharing the data of ``o``."""
    x = D.objects.new(o.name + "_i", o.data)
    x.location = loc
    x.rotation_euler = (0, 0, rot)
    x.scale = (scale,) * 3 if np.isscalar(scale) else scale
    (link or sc.collection).objects.link(x)
    return x


lib = coll("lib", True)
bm, br = blademat("blade_f", 1.5, 1.08), blademat("blade_r", 1.75, 1.15)
DN = (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.1, 0.04)
fp = [
    [patch(f"fw{j}_{i}", 1.0, int(16000 * q), 0.013, 0.0017, bm, lib) for i in range(2)]
    for j, q in enumerate(DN)
]
rp = [patch(f"ro{i}", 2.0, 9000, 0.062, 0.0042, br, lib) for i in range(3)]
for tile_x in range(-10, 21):
    for tile_y in range(-34, 20):
        q = max(0.0, abs(tile_y + 1) - 6) / 27
        j = q * len(DN) - 0.5 + random.uniform(-0.5, 0.5)
        if j < len(DN) - 0.5:
            inst(
                random.choice(fp[int(np.clip(round(j), 0, len(DN) - 1))]),
                (tile_x + 0.5, tile_y + 0.5, 0),
                random.randrange(4) * math.pi / 2,
                (1, 1, max(0.25, 1 - 0.85 * q)),
            )
for tile_x in range(18, 58, 2):
    for tile_y in range(-34, 30, 2):
        if abs(tile_y) < (tile_x + 8) * 0.75 + 4:
            o_ = inst(
                random.choice(rp),
                (tile_x + 1, tile_y + 1, hz(tile_x + 1, tile_y + 1) - 0.004),
                0,
                (1, 1, random.uniform(0.8, 1.25)),
            )
            o_.rotation_euler = (*slope(tile_x + 1, tile_y + 1), 0)


def leafmat(name, cA, cB):
    """Create a translucent two-tone foliage material."""
    m = D.materials.new(name)
    N = NT(m)
    r = N.n("ShaderNodeObjectInfo").outputs["Random"]
    w = N.n(
        "ShaderNodeTexNoise",
        {
            "Vector": N.n("ShaderNodeNewGeometry").outputs["Position"],
            "Scale": 0.9,
            "Detail": 3.0,
        },
    ).outputs[0]
    f = N.math(
        "ADD",
        N.math("MULTIPLY", r, 0.55),
        N.math("SUBTRACT", N.math("MULTIPLY", w, 1.1), 0.3),
        True,
    )
    c_ = N.mix(f, (*cA, 1), (*cB, 1))
    d = N.n(
        "ShaderNodeBsdfPrincipled",
        {"Base Color": c_, "Roughness": 0.6, "Specular IOR Level": 0.25},
    )
    tr = N.n("ShaderNodeBsdfTranslucent", {0: c_})
    mx = N.n("ShaderNodeMixShader", {0: 0.35, 1: d.outputs[0], 2: tr.outputs[0]})
    finish(N, mx.outputs[0])
    return m


bark = simple("bark", (0.16, 0.115, 0.080), 0.9)
LM = [
    leafmat("leafA", (0.050, 0.125, 0.018), (0.130, 0.230, 0.034)),
    leafmat("leafB", (0.036, 0.100, 0.020), (0.095, 0.190, 0.036)),
    leafmat("leafC", (0.080, 0.140, 0.018), (0.180, 0.250, 0.042)),
]
PM = leafmat("pine", (0.022, 0.066, 0.024), (0.050, 0.115, 0.038))


def cards(c_, nrm, s, mat, name):
    """Create randomized leaf quads around the centres ``c_``."""
    n = len(c_)
    a = rng.standard_normal((n, 3))
    a -= (a * nrm).sum(1)[:, None] * nrm * 0.75
    a /= np.linalg.norm(a, axis=1)[:, None]
    b_ = np.cross(nrm + 0.7 * rng.standard_normal((n, 3)), a)
    b_ /= np.linalg.norm(b_, axis=1)[:, None]
    s = s[:, None]
    v = np.stack(
        [c_ - a * s, c_ - b_ * s * 0.45, c_ + a * s, c_ + b_ * s * 0.45], 1
    ).reshape(-1, 3)
    return mesh(name, v, np.arange(4 * n).reshape(-1, 4), mat, False, lib)


def tube(pts, rad, k=9):
    """Return ring vertices and quads for a tapered tube."""
    v, f = [], []
    for i, (p, r) in enumerate(zip(pts, rad, strict=False)):
        for j in range(k):
            a = 2 * math.pi * j / k
            v.append((p[0] + r * math.cos(a), p[1] + r * math.sin(a), p[2]))
        if i:
            for j in range(k):
                q = (i - 1) * k
                f.append((q + j, q + (j + 1) % k, q + k + (j + 1) % k, q + k + j))
    return v, f


def broad(i, ht, mat):
    """Build the foliage and trunk of one broadleaf tree."""
    nb = 64
    z0 = ht * 0.24
    cen, rad = [], []
    for _ in range(nb):
        z = rng.uniform(z0 + 1.2, ht - 1.4)
        w = (
            ht
            * 0.30
            * math.sin(math.pi * min(1, (z - z0 + 1.0) / (ht - z0 + 0.8))) ** 0.7
        )
        a = rng.uniform(0, 2 * math.pi)
        r = w * rng.uniform(0.25, 1.12) ** 0.6
        cen.append((r * math.cos(a), r * math.sin(a), z))
        rad.append(rng.uniform(0.055, 0.115) * ht)
    P_, Nn = [], []
    for c_, r in zip(cen, rad, strict=False):
        n = int(2300 * (r / 1.2) ** 2) + 350
        u = rng.standard_normal((n, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        P_.append(
            np.array(c_)
            + u
            * r
            * (
                rng.uniform(0.45, 1.0, (n, 1)) ** 0.5 * 1.22
                + rng.normal(0, 0.07, (n, 1))
            )
            * [1, 1, 0.72]
        )
        Nn.append(u)
    points, normals = np.concatenate(P_), np.concatenate(Nn)
    o = cards(points, normals, rng.uniform(0.065, 0.14, len(points)), mat, f"broad{i}")
    v, f = tube(
        [
            (0, 0, -0.5),
            (0.05, 0, ht * 0.2),
            (0.1, 0.1, ht * 0.45),
            (0.1, 0.1, ht * 0.7),
        ],
        [ht * 0.028, ht * 0.02, ht * 0.014, 0.04],
    )
    return o, mesh(f"btr{i}", v, f, bark, True, lib)


def pine(i, ht):
    """Build the foliage and trunk of one pine tree."""
    P_, Nn = [], []
    z = ht * 0.12
    while z < ht:
        R = ht * 0.19 * (1 - z / ht) ** 0.8 + 0.12
        n = int(1000 * R) + 140
        a = rng.uniform(0, 2 * math.pi, n)
        r = R * np.sqrt(rng.uniform(0.05, 1, n)) * (1 + 0.18 * np.sin(a * 7 + z))
        P_.append(
            np.stack(
                [r * np.cos(a), r * np.sin(a), z - r * 0.42 + rng.normal(0, 0.12, n)], 1
            )
        )
        Nn.append(np.stack([np.cos(a) * 0.5, np.sin(a) * 0.5, np.full(n, 0.85)], 1))
        z += ht * 0.032
    points, normals = np.concatenate(P_), np.concatenate(Nn)
    o = cards(points, normals, rng.uniform(0.06, 0.15, len(points)), PM, f"pine{i}")
    v, f = tube([(0, 0, -0.5), (0, 0, ht * 0.96)], [ht * 0.018, 0.02])
    return o, mesh(f"ptr{i}", v, f, bark, True, lib)


TR = [broad(i, h_, LM[i % 3]) for i, h_ in enumerate((11.0, 13.5, 15.0, 12.0, 16.5))]
PI = [pine(i, h_) for i, h_ in enumerate((15.0, 18.5, 21.0))]


def tree(x, y):
    """Instance a random tree at ``(x, y)``."""
    a = random.choice(PI if random.random() < 0.30 else TR)
    s = random.uniform(0.8, 1.2)
    r = random.uniform(0, 6.28)
    z = hz(x, y)
    for o in a:
        inst(o, (x, y, z), r, s)


nt = 0
for sd in (-1, 1):
    for y in np.arange(75, -400, -5.2):
        for row in range(3):
            if random.random() < 0.86:
                x = sd * (
                    random.uniform(33, 40)
                    + row * 9
                    + 3.5 * math.sin(y / 27.0 + sd)
                    + (
                        26 * math.exp(-((y / 48.0) ** 4))
                        if sd > 0
                        else 8 * math.exp(-((y / 40.0) ** 4))
                    )
                )
                tree(x, y + random.uniform(-2.4, 2.4))
                nt += 1
for tree_x in np.arange(-70, 71, 5.0):
    for row in range(3):
        tree(tree_x + random.uniform(-2, 2), -366 - row * 8 + random.uniform(-3, 3))
        nt += 1

sb = []
for i in range(3):
    u = rng.standard_normal((2600, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    u[:, 2] = np.abs(u[:, 2])
    sb.append(
        cards(
            u * [1.7, 1.5, 1.25] * rng.uniform(0.7, 1.05, (2600, 1)),
            u,
            rng.uniform(0.07, 0.14, 2600),
            LM[i],
            f"shrub{i}",
        )
    )
for sd in (-1, 1):
    for y in np.arange(60, -380, -2.6):
        x = sd * (
            random.uniform(32, 46)
            + 3.5 * math.sin(y / 27.0 + sd)
            + (
                26 * math.exp(-((y / 48.0) ** 4))
                if sd > 0
                else 8 * math.exp(-((y / 40.0) ** 4))
            )
        )
        inst(
            random.choice(sb),
            (x, y, hz(x, y) - 0.1),
            random.uniform(0, 6.28),
            random.uniform(0.6, 1.3),
        )

# Flag, wooden tee at exact 6.77 cm winning height, and dimpled ball
white = simple("white", (0.85, 0.85, 0.85), 0.4)
red = simple("red", (0.70, 0.02, 0.02), 0.5)
fz = hz(GC[0], GC[1])
v, f = tube([(GC[0], GC[1], fz), (GC[0], GC[1], fz + 3.2)], [0.035, 0.035])
mesh("pin", v, f, white)
fv, ff = [], []
for i in range(14):
    a = i / 13.0
    y_ = 0.18 * math.sin(a * 6)
    fv += [
        (GC[0] + a * 1.5, GC[1] + y_ * a, fz + 3.15),
        (GC[0] + a * 1.5, GC[1] + y_ * a, fz + 3.15 - 0.55 * 1.6),
    ]
    if i:
        ff += [(2 * i - 2, 2 * i, 2 * i + 1, 2 * i - 1)]
mesh("flag", fv, ff, red)

bmat = D.materials.new("ball")
N = NT(bmat)
vo = N.n(
    "ShaderNodeTexVoronoi",
    {"Vector": N.n("ShaderNodeTexCoord").outputs["Object"], "Scale": 300.0},
).outputs[0]
bp = N.n("ShaderNodeBump", {"Height": vo, "Strength": 0.5, "Distance": 0.001}).outputs[
    0
]
N.n(
    "ShaderNodeOutputMaterial",
    {
        0: N.n(
            "ShaderNodeBsdfPrincipled",
            {"Base Color": (0.93, 0.93, 0.93, 1), "Roughness": 0.28, "Normal": bp},
        ).outputs[0]
    },
)
bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=RB)
BO = bpy.context.object
BO.data.materials.append(bmat)
for p in BO.data.polygons:
    p.use_smooth = True

# ---------- Golfer (flat 10 mm polo collar + Senior/Soft shaft recoil + rolled face)
J = json.loads((WORK_DIR / f"static_{KEY}.json").read_text(encoding="utf-8"))
Z = np.load(WORK_DIR / f"mesh_{KEY}.npz")
US = Z["us"]
GV, GX, GR = Z["V"], Z["X"], Z["R"]

MAT: dict = {}
SHIRT, CUFF = ((0.012, 0.085, 0.36), (0.014, 0.10, 0.41))


def gmat(n: str):
    """Return the cached render material for golfer material ``n``."""
    if n in MAT:
        return MAT[n]
    c_ = np.array(J["mats"][n]["rgba"][:3]) ** 2.2
    label = n.lower()
    kw: dict = {"rough": 0.75, "spec": 0.25}
    if "skin_2" in label:
        c_ = np.array((0.60, 0.335, 0.225))
        kw = {"rough": 0.48, "spec": 0.35, "sss": 0.25, "bump": (420.0, 0.12)}
    elif "satin" in label:
        c_ = np.array((0.34, 0.36, 0.40))
        kw = {"rough": 0.24, "metal": 1.0, "spec": 0.5}
    elif "grip" in label:
        c_ = np.array((0.012, 0.012, 0.013))
        kw = {"rough": 0.7, "bump": (500.0, 0.5)}
    elif "trousers" in label:
        c_ = np.array((0.050, 0.056, 0.068))
        kw = {"rough": 0.85, "spec": 0.2, "bump": (900.0, 0.35)}
    elif "cuff" in label:
        c_ = np.array(CUFF)
        kw = {"rough": 0.72, "spec": 0.3, "bump": (900.0, 0.35)}
    elif any(x in label for x in ("collar_tip", "polo")):
        c_ = np.array((0.80, 0.80, 0.80))
        kw = {"rough": 0.8, "bump": (900.0, 0.3)}
    elif any(x in label for x in ("shirt", "collar", "placket")):
        c_ = np.array(SHIRT) if "placket" not in label else np.array(CUFF)
        kw = {"rough": 0.72, "spec": 0.3, "bump": (900.0, 0.35)}
    elif "belt" in label:
        c_ = np.array((0.012, 0.012, 0.014))
        kw = {"rough": 0.4}
    elif "buckle" in label:
        c_ = np.array((0.7, 0.7, 0.72))
        kw = {"rough": 0.25, "metal": 1.0}
    elif "shoe_leather" in label:
        c_ = np.array((0.78, 0.78, 0.77))
        kw = {"rough": 0.4}
    elif "saddle" in label:
        c_ = np.array((0.22, 0.20, 0.18))
        kw = {"rough": 0.45}
    elif "eye" in label or "pupil" in label or "iris" in label:
        kw = {"rough": 0.12, "spec": 0.6}
    elif "hair" in label and "brow" not in label:
        c_ = np.array((0.215, 0.125, 0.050))
        kw = {"rough": 0.55, "spec": 0.35, "bump": (160.0, 0.8)}
    MAT[n] = simple("g_" + n, tuple(c_), **kw)
    return MAT[n]


gc = coll("golfer")
SK, GE = [], []
ref = GV[0]
for s_ in J["skins"]:
    v = ref[s_["va"] : s_["va"] + s_["vn"]]
    _, first, inv = np.unique(
        np.round(v, 5), axis=0, return_index=True, return_inverse=True
    )
    inv = inv.ravel()
    f = inv[np.array(s_["faces"])]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    o = mesh(s_["name"], v[first], f, gmat(s_["mat"]), True, gc)
    SK.append((o, s_["va"] + first))
    if s_["name"].split("_")[-1] in ("skin", "shirt", "trousers", "L", "R"):
        q = o.modifiers.new("sub", "SUBSURF")
        q.levels = q.render_levels = 1
for g_ in J["geoms"]:
    v = np.array(g_["verts"], np.float32)
    _, first, inv = np.unique(
        np.round(v, 6), axis=0, return_index=True, return_inverse=True
    )
    f = inv.ravel()[np.array(g_["faces"])]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    o = mesh(g_["name"], v[first], f, gmat(g_["mat"]), True, gc)
    GE.append(o)
    if any(x in g_["name"] for x in ("shaft", "grip", "_head", "sole", "garment")):
        o.data.set_sharp_from_angle(angle=math.radians(38))

Rz = np.eye(3)


def golfer(u: float):
    """Apply cached golfer vertices and part transforms for sample ``u``."""
    i = int(np.argmin(np.abs(US - u)))
    assert abs(US[i] - u) < 0.02, (u, US[i])
    V_ = GV[i]
    for o, ix in SK:
        o.data.vertices.foreach_set("co", V_[ix].ravel())
        o.data.update()
    P = GX[i]
    for o, p, r in zip(GE, P, GR[i], strict=True):
        R = Rz @ r.reshape(3, 3)
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = p
        o.matrix_world = Matrix(M.tolist())


# ---------- Sky, sun, camera, Cycles OPTIX
w_sky = D.worlds.new("w")
sc.world = w_sky
N = NT(w_sky)
sun_el = math.radians(42)
dirv = N.n("ShaderNodeTexCoord").outputs["Generated"]
z = N.n("ShaderNodeSeparateXYZ", {0: dirv}).outputs[2]
ramp = N.n("ShaderNodeValToRGB", {0: z})
e = ramp.color_ramp.elements
e[0].position = 0.0
e[0].color = (0.62, 0.76, 0.92, 1)
e[1].position = 0.55
e[1].color = (0.075, 0.22, 0.62, 1)
q_e = e.new(0.14)
q_e.color = (0.30, 0.53, 0.86, 1)
pz = N.math("ADD", N.math("MAXIMUM", z, 0.0), 0.10)
sx = N.n("ShaderNodeSeparateXYZ", {0: dirv})
pv = N.n(
    "ShaderNodeCombineXYZ",
    {
        0: N.math("DIVIDE", sx.outputs[0], pz),
        1: N.math("DIVIDE", sx.outputs[1], pz),
        2: 3.7,
    },
).outputs[0]
cn = N.n(
    "ShaderNodeTexNoise",
    {"Vector": pv, "Scale": 0.62, "Detail": 9.0, "Roughness": 0.58, "Distortion": 0.25},
).outputs[0]
cf_ = N.math(
    "MULTIPLY",
    N.math(
        "MULTIPLY",
        N.math("MULTIPLY", N.math("SUBTRACT", cn, 0.52), 5.0, True),
        N.math("MULTIPLY", N.math("SUBTRACT", z, 0.015), 9.0, True),
    ),
    0.85,
)
skyc = N.mix(cf_, ramp.outputs[0], (0.95, 0.96, 0.98, 1))
N.n(
    "ShaderNodeOutputWorld",
    {0: N.n("ShaderNodeBackground", {0: skyc, 1: 0.95}).outputs[0]},
)

L_sun = D.lights.new("sun", "SUN")
L_sun.energy = 5.2
L_sun.angle = math.radians(0.8)
L_sun.color = (1.0, 0.94, 0.84)
lo = D.objects.new("sun", L_sun)
sc.collection.objects.link(lo)
sdir = Vector(
    (
        -math.cos(sun_el) * math.cos(math.radians(48)),
        math.cos(sun_el) * math.sin(math.radians(48)),
        math.sin(sun_el),
    )
)
lo.rotation_euler = sdir.to_track_quat("Z", "Y").to_euler()

cd = D.cameras.new("cam")
co = D.objects.new("cam", cd)
sc.collection.objects.link(co)
sc.camera = co
cd.sensor_fit = "VERTICAL"
cd.clip_start = 0.05
cd.clip_end = 5000


def camera(c_):
    """Place the camera from an eye, target and field of view."""
    co.location = c_["eye"]
    co.rotation_euler = (
        (Vector(c_["at"]) - Vector(c_["eye"])).to_track_quat("-Z", "Y").to_euler()
    )
    cd.angle = math.radians(float(c_["fov"]))


sc.render.engine = "CYCLES"
pr = bpy.context.preferences.addons["cycles"].preferences
pr.compute_device_type = "OPTIX"
pr.get_devices()
for dv in pr.devices:
    dv.use = dv.type == "OPTIX"

cy = sc.cycles
cy.device = "GPU"
cy.samples = spp
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.03
cy.use_denoising = True
cy.denoiser = "OPTIX"
cy.max_bounces = 5
cy.diffuse_bounces = 2
cy.glossy_bounces = 2
cy.transmission_bounces = 2
cy.transparent_max_bounces = 4
cy.caustics_reflective = cy.caustics_refractive = False
cy.seed = 1
cy.sample_clamp_indirect = 4
sc.render.use_persistent_data = True
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Punchy"
sc.view_settings.exposure = 0.95
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.compression = 15

TLN = TLJ["frames"]
print(f"BUILD {time.time() - t0:.1f}s trees {nt} spp {spp}", flush=True)
out = WORK_DIR / (("fr_" if mode == "full" else "ks_") + KEY)
todo = [
    i
    for i in (range(len(TLN)) if mode == "full" else TLJ["keys"])
    if i % PART[1] == PART[0]
]
for i in todo:
    q = TLN[i]
    panes = [p for p in ("fo", "dtl") if not (out / p / f"{i:05d}.png").exists()]
    if not panes:
        continue
    if __import__("shutil").disk_usage(WORK_DIR).free < 21.5 * 2**30:
        print("FRAME STOP: output free space near the floor", flush=True)
        break
    golfer(q["u"])
    BO.location = q["ball"]
    BO.hide_render = False
    for p in panes:
        camera(TLJ["cam"][p])
        sc.render.resolution_x, sc.render.resolution_y = TLJ["pane"][p]
        t_s = time.time()
        tmp = out / p / f"tmp_{i:05d}.png"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        sc.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        os.replace(tmp, out / p / f"{i:05d}.png")
        print(f"FRAME {p} {i:03d} {time.time() - t_s:.2f}s", flush=True)
