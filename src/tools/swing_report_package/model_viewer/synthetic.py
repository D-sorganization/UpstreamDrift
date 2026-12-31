"""An invented golfer swinging an invented club, to try the viewer and test it.

Shapes, motion and loads come from the short formulas below. No person was
measured and no simulation was run, so no number here describes a real swing.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import Scene, validate_scene

EVENTS = {"Address": 0.0, "Top": 0.8, "Impact": 1.05, "Finish": 1.4}
#: Bone -> (start point, end point, radii along its x and y axes [m], mass [kg]).
BONES = {
    "Pelvis": ("Hips", "Waist", 0.12, 0.17, 11.0),
    "Thorax": ("Waist", "Neck", 0.12, 0.18, 24.0),
    "Head": ("Neck", "Crown", 0.095, 0.08, 5.0),
    "Lead Upper Arm": ("Lead Shoulder", "Lead Elbow", 0.05, 0.05, 2.0),
    "Lead Forearm": ("Lead Elbow", "Hands", 0.038, 0.038, 1.6),
    "Trail Upper Arm": ("Trail Shoulder", "Trail Elbow", 0.05, 0.05, 2.0),
    "Trail Forearm": ("Trail Elbow", "Hands", 0.038, 0.038, 1.6),
    "Lead Thigh": ("Lead Hip", "Lead Knee", 0.08, 0.08, 10.0),
    "Lead Shank": ("Lead Knee", "Lead Ankle", 0.05, 0.05, 4.0),
    "Trail Thigh": ("Trail Hip", "Trail Knee", 0.08, 0.08, 10.0),
    "Trail Shank": ("Trail Knee", "Trail Ankle", 0.05, 0.05, 4.0),
    "Club": ("Hands", "Clubhead", 0.007, 0.007, 0.35),
}
JOINED = [("Hips", "Lead Hip"), ("Hips", "Trail Hip")]
JOINED += [("Neck", "Lead Shoulder"), ("Neck", "Trail Shoulder")]
_RINGS, _SIDES = 11, 14
#: Lengths [m] of the two equal bones of each arm and leg, long enough that no
#: pose of the invented swing is out of reach.
ARM_BONE_M, LEG_BONE_M = 0.37, 0.47


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _joint(
    root: np.ndarray, end: np.ndarray, out: np.ndarray, bone_m: float
) -> np.ndarray:
    """Joint of two ``bone_m`` bones from ``root`` to ``end``, bent towards ``out``.

    Raises:
        ValueError: If ``end`` is out of reach, rather than stretching a bone.
    """
    half = np.linalg.norm(end - root, axis=1, keepdims=True) / 2
    if (half > bone_m).any():
        raise ValueError(f"two {bone_m} m bones cannot reach {2 * half.max():.3f} m")
    along = _unit(end - root)
    side = _unit(out - np.sum(out * along, axis=1, keepdims=True) * along)
    return root + along * half + side * np.sqrt(bone_m**2 - half**2)


def _points(t: np.ndarray) -> dict[str, np.ndarray]:
    knots = list(EVENTS.values())
    ease = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, 2)
    start, stop = np.array(knots)[ease], np.array(knots)[ease + 1]
    share = (t - start) / (stop - start)
    smooth = np.where(ease == 0, share**2 * (3 - 2 * share), share**2)
    smooth = np.where(ease == 2, 1 - (1 - share) ** 2, smooth)

    def swing(values: list[float]) -> np.ndarray:
        angle = np.radians(values)
        return angle[ease] + (angle[ease + 1] - angle[ease]) * smooth

    def ring(centre: np.ndarray, radius: float, angle: np.ndarray) -> np.ndarray:
        down, back = np.array([0.6, 0.0, -0.8]), np.array([0.0, -1.0, 0.0])
        turn = np.cos(angle)[:, None] * down + np.sin(angle)[:, None] * back
        return centre + radius * turn

    def about_z(v: list[float], angle: np.ndarray) -> np.ndarray:
        return Rotation.from_rotvec(np.outer(-angle, [0, 0, 1])).apply(v)

    arms, wrist = swing([0, 140, 0, -130]), swing([0, 85, -4, -80])
    trunk, hips = swing([0, 85, -25, -95]), swing([0, 40, -35, -80])
    fixed = lambda *v: np.broadcast_to(np.array(v, float), (t.size, 3))  # noqa: E731
    neck, pelvis = fixed(0.12, 0, 1.45), fixed(-0.05, 0, 0.92)
    hands = ring(neck - [0, 0, 0.08], 0.58, arms)
    p = {
        "Hips": pelvis,
        "Waist": fixed(0.0, 0, 1.08),
        "Neck": neck,
        "Crown": fixed(0.2, 0, 1.74),
        "Hands": hands,
        "Clubhead": hands + ring(np.zeros(3), 1.05, arms + wrist),
    }
    for side, y in (("Lead", 1), ("Trail", -1)):
        p[f"{side} Hip"] = pelvis + about_z([0, 0.1 * y, 0], hips)
        p[f"{side} Ankle"] = fixed(0, 0.2 * y, 0.06)
        p[f"{side} Knee"] = _joint(
            p[f"{side} Hip"], p[f"{side} Ankle"], fixed(1, 0, 0), LEG_BONE_M
        )
        p[f"{side} Shoulder"] = neck + about_z([0, 0.19 * y, -0.06], trunk)
        p[f"{side} Elbow"] = _joint(
            p[f"{side} Shoulder"], hands, fixed(-0.2, y, -0.6), ARM_BONE_M
        )
    return p


def _frames(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Rotations with z along the bone and x as near world x as it allows."""
    z = _unit(end - start)
    x = np.array([1.0, 0.0, 0.05]) - np.sum([1.0, 0.0, 0.05] * z, 1, keepdims=True) * z
    x = _unit(x)
    return np.stack([x, np.cross(z, x), z], axis=2)


def _tube(length: float, a: float, b: float, base: int) -> tuple[np.ndarray, list]:
    """A closed capsule along z with elliptical sections."""
    s = (1 - np.cos(np.linspace(0, np.pi, _RINGS))) / 2
    girth = (1 - (2 * s - 1) ** 6) ** 0.5
    around = np.linspace(0, 2 * np.pi, _SIDES, endpoint=False)
    ring = [np.outer(girth, f(around)) * r for f, r in ((np.cos, a), (np.sin, b))]
    height = np.repeat(s * length, _SIDES).reshape(_RINGS, _SIDES)
    faces = []
    for i in range(_RINGS - 1):
        for j in range(_SIDES):
            k, m = base + i * _SIDES + j, base + i * _SIDES + (j + 1) % _SIDES
            faces += [[k, m, k + _SIDES], [m, m + _SIDES, k + _SIDES]]
    return np.stack([*ring, height], axis=2).reshape(-1, 3), faces


def _loads(t: np.ndarray, p: dict[str, np.ndarray]) -> Scene:
    pulse = np.exp(-(((t - 0.98) / 0.09) ** 2))[:, None]
    pull = _unit(p["Neck"] - p["Clubhead"])
    parts = {
        "ZTCF": (260 * pulse * pull, 8 * pulse * [0.8, 0, 0.6]),
        "ZVCF": (90 * pulse * [0, 1, 0] + [0, 0, 6.0], -14 * pulse * [0.8, 0, 0.6]),
    }
    total = [a + b for a, b in zip(parts["ZTCF"], parts["ZVCF"], strict=True)]
    parts = {"Total": (total[0], total[1]), **parts}
    rows = [
        (name, kind, case, value)
        for case, (force, couple) in parts.items()
        for name, kind, value in (
            ("Lead Hand", "force", 0.6 * force),
            ("Trail Hand", "force", 0.4 * force),
            ("Both Hands", "moment", couple),
        )
    ]
    grip = _unit(p["Clubhead"] - p["Hands"])
    where = {"Lead Hand": p["Hands"], "Trail Hand": p["Hands"] + 0.09 * grip}
    where["Both Hands"] = p["Hands"] + 0.045 * grip
    return {
        "load_names": np.array([row[0] for row in rows]),
        "load_kind": np.array([row[1] for row in rows]),
        "load_case": np.array([row[2] for row in rows]),
        "load_at_m": np.stack([where[row[0]] for row in rows], axis=1),
        "load_value": np.stack([row[3] for row in rows], axis=1),
    }


def synthetic_scene(samples: int = 141) -> Scene:
    """A valid scene with every layer. Equal arguments give equal scenes.

    Raises:
        ValueError: If ``samples`` is not a whole number of at least two.
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError(
            f"samples must be a whole number of at least two, got {samples!r}"
        )
    t = np.linspace(0, EVENTS["Finish"], samples)
    p = _points(t)
    names = list(p)
    pos: list[np.ndarray] = []
    turned: list[np.ndarray] = []
    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []
    owner, weight = [], []
    com, inertia, parents = (
        [],
        [],
        {end: n for n, (_, end, *_) in enumerate(BONES.values())},
    )
    for i, (start, end, a, b, mass) in enumerate(BONES.values()):
        frame = _frames(p[start], p[end])
        pos.append(p[start])
        turned.append(frame)
        length = float(np.linalg.norm(p[end][0] - p[start][0]))
        com.append([0, 0, length / 2])
        across = [(3 * r * r + length**2) / 12 for r in (b, a)]
        inertia.append(np.diag([*across, (a * a + b * b) / 4]) * mass)
        local, made = _tube(length, a, b, len(vertices) * _RINGS * _SIDES)
        vertices.append(p[start][0] + local @ frame[0].T)
        faces += made
        own = np.clip(0.5 + local[:, 2] / (0.3 * length), 0, 1)
        parent = parents.get(start, i)
        owner.append(np.tile([i, parent], (len(local), 1)))
        if parent == i:  # root bone: no parent to blend to, stay rigid
            weight.append(np.tile([1.0, 0.0], (len(local), 1)))
        else:
            weight.append(np.stack([own, 1 - own], axis=1))
    quats = Rotation.from_matrix(np.stack(turned, 1).reshape(-1, 3, 3)).as_quat()
    body_quat = quats[:, [3, 0, 1, 2]].reshape(samples, len(BONES), 4)
    body_pos = np.stack(pos, axis=1)
    links = [(s, e) for s, e, *_ in BONES.values()] + JOINED
    return validate_scene(
        {
            "t": t,
            "body_names": np.array(list(BONES)),
            "body_pos_m": body_pos,
            "body_quat_wxyz": body_quat,
            "point_names": np.array(names),
            "point_pos_m": np.stack(list(p.values()), axis=1),
            "skeleton_links": np.array([[names.index(x) for x in ln] for ln in links]),
            "event_names": np.array(list(EVENTS)),
            "event_time_s": np.array(list(EVENTS.values())),
            "target_direction": np.array([0.0, 1.0, 0.0]),
            "handedness": np.array("right"),
            "skin_vertices_m": np.concatenate(vertices),
            "skin_faces": np.array(faces),
            "skin_body": np.concatenate(owner),
            "skin_weight": np.concatenate(weight),
            "skin_bind_pos_m": body_pos[0],
            "skin_bind_quat_wxyz": body_quat[0],
            "segment_body": np.arange(len(BONES)),
            "segment_com_m": np.array(com),
            "segment_mass_kg": np.array([bone[4] for bone in BONES.values()]),
            "segment_inertia_kg_m2": np.array(inertia),
            **_loads(t, p),
        }
    )
