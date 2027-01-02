"""Strand hair, brows and face tint for the canonical Blender golfer (#18391).

All geometry is generated here (no third-party assets, no real-person likeness).
The pure functions need only numpy and work in the rigid head's local frame, so
the strands are built once and then follow the head transform every frame.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Project = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
_JITTER = 0.25  # per-strand random deviation from the combed flow


@dataclass(frozen=True)
class HeadFrame:
    """Orthonormal head axes, expressed in the head's local coordinates."""

    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    centre: np.ndarray


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def head_frame(eye_l: np.ndarray, eye_r: np.ndarray, centre: np.ndarray) -> HeadFrame:
    """Derive the head axes from the two eye centres and the head centre."""
    across = np.asarray(eye_r, float) - np.asarray(eye_l, float)
    if np.linalg.norm(across) < 1e-6:
        raise ValueError("eye centres must be distinct")
    right = _unit(across)
    ahead = (np.asarray(eye_l, float) + eye_r) / 2 - centre
    ahead = ahead - right * (ahead @ right)
    if np.linalg.norm(ahead) < 1e-6:
        raise ValueError("head centre must lie behind the eyes")
    forward = _unit(ahead)
    up = _unit(np.cross(right, forward))
    return HeadFrame(forward, right, up, np.asarray(centre, float))


def outward_triangles(
    verts: np.ndarray, tris: np.ndarray, centre: np.ndarray
) -> np.ndarray:
    """Triangles of a closed shell whose winding normal points away from ``centre``."""
    a, b, c = (verts[tris[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    keep = ((a + b + c) / 3 - centre) * normal
    return tris[keep.sum(1) > 0]


def sample_roots(
    verts: np.ndarray, tris: np.ndarray, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted random points and unit normals on a triangle surface."""
    if count <= 0 or len(tris) == 0:
        raise ValueError("need a positive count and a non-empty surface")
    a, b, c = (verts[tris[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    pick = rng.choice(len(tris), count, p=area / area.sum())
    r1 = np.sqrt(rng.random(count))[:, None]
    r2 = rng.random(count)[:, None]
    roots = a[pick] * (1 - r1) + b[pick] * r1 * (1 - r2) + c[pick] * r1 * r2
    return roots, _unit(cross[pick])


def comb_direction(roots: np.ndarray, frame: HeadFrame) -> np.ndarray:
    """Side-parted short cut: back and across on top, down at the sides and back."""
    rel = roots - frame.centre
    height = rel @ frame.up
    span = max(float(height.max() - height.min()), 1e-6)
    top = np.clip((height - height.min()) / span * 2 - 0.6, 0, 1)[:, None]
    part = np.where(rel @ frame.right > 0.025, 1.0, -0.45)[:, None]
    on_top = -0.8 * frame.forward - part * frame.right + 0.15 * frame.up
    on_side = -0.6 * frame.forward - frame.up
    return _unit(top * on_top + (1 - top) * on_side)


def strand_lengths(
    roots: np.ndarray, frame: HeadFrame, side: float, top: float
) -> np.ndarray:
    """Per-root length, short at the sides and longer toward the crown."""
    if not 0 < side <= top:
        raise ValueError("lengths must satisfy 0 < side <= top")
    height = (roots - frame.centre) @ frame.up
    t = (height - height.min()) / max(float(np.ptp(height)), 1e-6)
    t = np.clip((t - 0.35) / 0.45, 0, 1)
    length = side + (top - side) * t * t * (3 - 2 * t)
    ahead = (roots - frame.centre) @ frame.forward
    start = float(np.quantile(ahead, 0.7))
    fringe = np.clip((ahead - start) / max(float(ahead.max()) - start, 1e-6), 0, 1)
    return length * (1 - 0.65 * fringe)


def grow_strands(
    roots: np.ndarray,
    normals: np.ndarray,
    flow: np.ndarray,
    lengths: np.ndarray,
    *,
    points: int,
    lift: float,
    project: Project | None = None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Grow ``(n, points, 3)`` strands from ``roots`` along ``flow`` over a surface.

    ``project`` maps points to their nearest surface points and normals; with it a
    strand never sinks below its target height above the surface.
    """
    if points < 2 or lift < 0:
        raise ValueError("need at least two points and a non-negative lift")
    n = len(roots)
    out = np.empty((n, points, 3))
    out[:, 0] = roots
    wander = _unit(flow + _JITTER * rng.standard_normal((n, 3)))
    rise = lift * (0.4 + 0.6 * rng.random(n))
    normal = normals
    for k in range(1, points):
        tangent = _unit(wander - normal * (wander * normal).sum(1)[:, None])
        p = out[:, k - 1] + tangent * (lengths / (points - 1))[:, None]
        height = (rise * np.sin(np.pi * 0.75 * k / (points - 1)))[:, None]
        if project is None:
            p = p + normal * (height - ((p - roots) * normal).sum(1)[:, None]).clip(0)
        else:
            near, normal = project(p)
            under = height - ((p - near) * normal).sum(1)[:, None]
            p = p + normal * under.clip(0)
        out[:, k] = p
    return out


def strand_radii(count: int, points: int, root: float) -> np.ndarray:
    """Tapered per-point radius, flattened in strand order."""
    if root <= 0:
        raise ValueError("root radius must be positive")
    return np.tile(np.linspace(root, root * 0.25, points), count)


def face_tint(
    verts: np.ndarray, frame: HeadFrame, eyes: np.ndarray, mouth: np.ndarray
) -> np.ndarray:
    """Per-vertex multiplicative skin tint: lips, cheek warmth and jaw shade."""
    tint = np.ones((len(verts), 3))

    def blend(centre: np.ndarray, radii: tuple[float, float, float], rgb, amount):
        d = verts - centre
        q = sum(
            ((d @ axis) / r) ** 2
            for axis, r in zip(
                (frame.right, frame.up, frame.forward), radii, strict=True
            )
        )
        w = (amount * np.clip(1.6 - 1.6 * q, 0, 1))[:, None]
        tint[:] = tint * (1 - w) + np.asarray(rgb) * w

    jaw = mouth - 0.022 * frame.up - 0.02 * frame.forward
    blend(jaw, (0.065, 0.035, 0.06), (0.74, 0.72, 0.72), 0.8)
    for eye in eyes:
        cheek = eye - 0.038 * frame.up
        blend(cheek, (0.028, 0.022, 0.035), (1.06, 0.78, 0.74), 0.6)
    blend(mouth, (0.027, 0.0095, 0.022), (0.92, 0.50, 0.50), 1.0)
    return tint


# ---------- Blender side (imports bpy lazily so the maths stays testable)


def _hair_material(name: str, colour: tuple[float, float, float], rough: float):
    import bpy

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    info = t.nodes.new("ShaderNodeHairInfo")
    ramp = t.nodes.new("ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].color = (*(0.65 * c for c in colour), 1)
    e[1].color = (*(min(1.0, 1.5 * c) for c in colour), 1)
    t.links.new(info.outputs["Random"], ramp.inputs[0])
    bsdf = t.nodes.new("ShaderNodeBsdfHairPrincipled")
    bsdf.parametrization = "COLOR"
    t.links.new(ramp.outputs[0], bsdf.inputs["Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Radial Roughness"].default_value = 0.5
    out = t.nodes.new("ShaderNodeOutputMaterial")
    t.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return m


def _curves(name: str, strands: np.ndarray, radius: float, material, parent, link):
    import bpy

    n, points = strands.shape[:2]
    data = bpy.data.hair_curves.new(name)
    data.add_curves([points] * n)
    data.attributes["position"].data.foreach_set(
        "vector", strands.astype(np.float32).ravel()
    )
    if "radius" not in data.attributes:
        data.attributes.new("radius", "FLOAT", "POINT")
    data.attributes["radius"].data.foreach_set(
        "value", strand_radii(n, points, radius).astype(np.float32)
    )
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    link.objects.link(obj)
    obj.parent = parent
    return obj


def _mesh_arrays(obj) -> tuple[np.ndarray, np.ndarray]:
    me = obj.data
    verts: np.ndarray = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", verts)
    me.calc_loop_triangles()
    tris = np.array([t.vertices for t in me.loop_triangles])
    return verts.reshape(-1, 3).astype(float), tris


def _local_centre(part, head) -> np.ndarray:
    verts, _ = _mesh_arrays(part)
    m = np.array(head.matrix_world.inverted() @ part.matrix_world)
    return verts.mean(0) @ m[:3, :3].T + m[:3, 3]


def build(parts: dict, link, seed: int = 11, count: int = 42000) -> list:
    """Add hair, brow strands and face tint to posed head objects.

    ``parts`` maps ``head, hair, eye_l, eye_r, brow_l, brow_r, mouth`` to Blender
    objects already placed in one pose. New objects are parented to the head.
    """
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    bpy.context.view_layer.update()
    head = parts["head"]
    rng = np.random.default_rng(seed)
    head_v, _ = _mesh_arrays(head)
    eyes = np.stack([_local_centre(parts[k], head) for k in ("eye_l", "eye_r")])
    frame = head_frame(eyes[0], eyes[1], head_v.mean(0))

    shell_v, shell_t = _mesh_arrays(parts["hair"])
    m = np.array(head.matrix_world.inverted() @ parts["hair"].matrix_world)
    shell_v = shell_v @ m[:3, :3].T + m[:3, 3]
    outer = outward_triangles(shell_v, shell_t, frame.centre)
    tree = BVHTree.FromPolygons(shell_v.tolist(), outer.tolist())

    def project(p: np.ndarray):
        near, normal = np.empty_like(p), np.empty_like(p)
        for i, q in enumerate(p):
            hit = tree.find_nearest(Vector(q))
            near[i], normal[i] = hit[0], hit[1]
        return near, normal

    _darken(parts["hair"], 0.55)
    roots, normals = sample_roots(shell_v, outer, count, rng)
    strands = grow_strands(
        roots,
        normals,
        comb_direction(roots, frame),
        strand_lengths(roots, frame, 0.012, 0.052) * rng.uniform(0.7, 1.15, count),
        points=6,
        lift=0.0065,
        project=project,
        rng=rng,
    )
    hair_mat = _hair_material("strand_hair", (0.17, 0.095, 0.040), 0.35)
    made = [_curves("golfer_hair", strands, 0.00022, hair_mat, head, link)]

    brow_mat = _hair_material("strand_brow", (0.085, 0.048, 0.022), 0.45)
    for key, sign in (("brow_l", -1.0), ("brow_r", 1.0)):
        v, t = _mesh_arrays(parts[key])
        m = np.array(head.matrix_world.inverted() @ parts[key].matrix_world)
        v = v @ m[:3, :3].T + m[:3, 3]
        r, nrm = sample_roots(v, outward_triangles(v, t, v.mean(0)), 450, rng)
        flow = np.tile(_unit(sign * frame.right + 0.25 * frame.up), (len(r), 1))
        s = grow_strands(
            r,
            np.tile(frame.forward, (len(r), 1)),
            flow,
            np.full(len(r), 0.007),
            points=3,
            lift=0.0008,
            rng=rng,
        )
        made.append(_curves(f"golfer_{key}", s, 0.00016, brow_mat, head, link))

    tint = face_tint(head_v, frame, eyes, _local_centre(parts["mouth"], head))
    attr = head.data.attributes.new("face_tint", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set(
        "color", np.c_[tint, np.ones(len(tint))].astype(np.float32).ravel()
    )
    _tint_skin(head)
    return made


def _darken(obj, factor: float) -> None:
    """Dim the scalp shell so gaps between strands read as roots, not paint."""
    mat = obj.data.materials[0].copy()
    obj.data.materials[0] = mat
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    colour = bsdf.inputs["Base Color"].default_value
    bsdf.inputs["Base Color"].default_value = (*(factor * c for c in colour[:3]), 1)


def _tint_skin(head) -> None:
    """Give the head its own skin material, multiplied by the face tint."""
    mat = head.data.materials[0].copy()
    head.data.materials[0] = mat
    t = mat.node_tree
    bsdf = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    base = tuple(bsdf.inputs["Base Color"].default_value)
    attr = t.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "face_tint"
    mix = t.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    mix.inputs[6].default_value = base
    t.links.new(attr.outputs["Color"], mix.inputs[7])
    t.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
