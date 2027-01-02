"""Piecewise elliptic solids and neutral-pose articulated inertia mapping."""

from copy import deepcopy
from typing import Any

import numpy as np

Record = dict[str, Any]
TENSOR = "inertia_com_kg_m2"


def profile(
    name: str, length: float, sections: list[list[float]], density: float
) -> Record:
    """Integrate linear diameter intervals at normalized axial stations in SI."""
    a = np.asarray(sections, dtype=float)
    t, w, d = a.T
    if (
        not np.isfinite(a).all()
        or not np.isfinite([length, density]).all()
        or min(length, density, w.min(), d.min()) <= 0
        or t[0] != 0
        or t[-1] != 1
        or np.any(np.diff(t) <= 0)
        or (name == "pelvis" and d.max() > 2 * d.min())
        or (name == "upper_arm" and (len(t) < 3 or w[-1] * d[-1] > w[0] * d[0]))
    ):
        raise ValueError("invalid segment profile")
    nodes, weights = np.polynomial.legendre.leggauss(3)
    u = t[:-1, None] + np.diff(t)[:, None] * (nodes + 1) / 2
    width, depth = np.interp(u, t, w), np.interp(u, t, d)
    dm = density * np.pi * width * depth * length * np.diff(t)[:, None] * weights / 8
    mass = dm.sum()
    z = (dm * u).sum() * length / mass
    second = np.array(
        [(dm * v**2).sum() for v in (depth / 4, width / 4, u * length - z)]
    )
    return {
        "mass_kg": float(mass),
        "com_m": [0.0, 0.0, float(z)],
        "density_kg_m3": density,
        "dimensions_m": [length, *a[0, 1:].tolist(), *a[-1, 1:].tolist()],
        "sections": sections,
        "inertia_com_kg_m2": np.diag(second.sum() - second).tolist(),
    }


def _rigid(matrix: Any) -> Any:
    a = np.asarray(matrix, dtype=float)
    r = a[:3, :3]
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1])
        or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-8)
        or np.linalg.det(r) < 0
    ):
        raise ValueError("invalid rigid transform")
    return a


def _moments(s: Record, frame: Any) -> tuple[float, Any, Any]:
    m = float(s["mass_kg"])
    c = np.asarray(s["com_m"])
    tensor = np.asarray(s[TENSOR])
    if (
        c.shape != (3,)
        or tensor.shape != (3, 3)
        or not np.isfinite([m, *c, *tensor.flat]).all()
        or m <= 0
        or not np.allclose(tensor, tensor.T, rtol=0, atol=1e-12)
    ):
        raise ValueError("invalid mass properties")
    e = np.linalg.eigvalsh(tensor)
    if e[0] <= 0 or e[-1] > e[0] + e[1] + 1e-12:
        raise ValueError("unrealizable inertia")
    r = frame[:3, :3]
    c = r @ c + frame[:3, 3]
    return m, m * c, r @ tensor @ r.T + m * ((c @ c) * np.eye(3) - np.outer(c, c))


def apply_segments(
    spec: Record,
    targets: dict[str, Record],
    frames: dict[str, dict[str, Any]],
    body_kg: float,
) -> Record:
    """Map each target into the first named solid, retaining satellite solids.

    Each transform maps segment coordinates to a solid's BODY coordinates.
    Supply split feet and forearms as separate targets. For the thorax and
    hands list clavicles and wrist links after the receiving solid. These
    retain their local inertia and are deducted at the neutral configuration.
    Unlisted solids must account for exactly the equipment mass.
    """
    out = deepcopy(spec)
    items = [s for b in out["bodies"] for s in b["solids"]]
    solids = {s["name"]: s for s in items}
    used: set[str] = set()
    if len(solids) != len(items) or targets.keys() != frames.keys() or not targets:
        raise ValueError("ambiguous mapping")
    for key, target in targets.items():
        group = frames[key]
        if not group or used.intersection(group) or not solids.keys() >= group.keys():
            raise ValueError("missing or repeated solid")
        used.update(group)
        receiver, *links = group
        m, h, j = _moments(target, np.eye(4))
        for link in links:
            s = solids[link]
            transform = np.linalg.solve(_rigid(group[link]), _rigid(s["placement"]))
            mass, first, second = _moments(s, transform)
            m -= mass
            h -= first
            j -= second
        if m <= 0:
            raise ValueError("satellites exceed segment mass")
        c = h / m
        central = j - m * ((c @ c) * np.eye(3) - np.outer(c, c))
        a = np.linalg.solve(
            _rigid(solids[receiver]["placement"]), _rigid(group[receiver])
        )
        r = a[:3, :3]
        dest = solids[receiver]
        dest.update(
            mass_kg=m,
            com_m=(r @ c + a[:3, 3]).tolist(),
            inertia_com_kg_m2=(r @ central @ r.T).tolist(),
        )
        _moments(dest, np.eye(4))
    for names, expected in [
        (used, body_kg),
        (solids.keys() - used, spec["club"]["total_mass_kg"]),
    ]:
        if not np.isclose(
            sum(solids[n]["mass_kg"] for n in names), expected, rtol=0, atol=1e-8
        ):
            raise ValueError("mass closure failed")
    return out


def _frame(origin: Any, z: Any, lateral: Any) -> Any:
    a = np.eye(4)
    z = z / np.linalg.norm(z)
    x = np.cross(lateral, z)
    x = x / np.linalg.norm(x)
    a[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    a[:3, 3] = origin
    return _rigid(a)


def _checked(parent: Record, parts: Record) -> Record:
    m, h, j = _moments(parent, np.eye(4))
    for part in parts.values():
        mass, first, second = _moments(part, np.eye(4))
        m -= mass
        h -= first
        j -= second
    if not np.allclose(np.r_[m, h, j.ravel()], 0, atol=1e-10):
        raise ValueError("inconsistent anatomical partition")
    return parts


def _foot_parts(segment: Record, variant: str) -> Record:
    """Match diagonal second moments by a common axial and transverse stretch."""
    v = segment["volume"]
    if variant == "volume":
        return _checked(v, v["parts"])
    p = segment["prior"]

    def variance(b: Record) -> Any:
        j = np.diag(b[TENSOR]) / b["mass_kg"]
        return j.sum() / 2 - j

    scale = np.sqrt(variance(p) / variance(v))
    parts = deepcopy(v["parts"])
    for part in parts.values():
        q = variance(part) * scale**2
        part["mass_kg"] *= p["mass_kg"] / v["mass_kg"]
        part[TENSOR] = np.diag((q.sum() - q) * part["mass_kg"]).tolist()
        part["com_m"] = (
            p["com_m"] + scale * (np.array(part["com_m"]) - v["com_m"])
        ).tolist()
    return _checked(p, parts)


def map_golfer(spec: Record, document: Record, variant: str) -> Record:
    """Return a new flexible-club spec with table or independent volume masses."""
    if variant not in {"volume", "prior"}:
        raise ValueError("unknown variant")
    segments = document["segments"]
    joints = {j["child"]: j for j in spec["joints"]}
    owners = {s["name"]: b["name"] for b in spec["bodies"] for s in b["solids"]}
    targets: Record = {}
    frames: Record = {}

    def find(suffix: str) -> str:
        matches = [n for n in owners if n.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"ambiguous or missing landmark {suffix}")
        return matches[0]

    def joint(suffix: str) -> Record:
        return joints[owners[find(suffix)]]

    def base(suffix: str) -> Any:
        return _rigid(joint(suffix)["parent_to_base"])

    def follower(suffix: str) -> Any:
        return _rigid(joint(suffix)["child_to_follower"])

    def child(suffix: str) -> Any:
        return follower(suffix) @ np.linalg.inv(base(suffix))

    def add(key: str, suffix: str, a: Any, part: Record | None = None) -> None:
        targets[key] = segments[key][variant] if part is None else part
        frames[key] = {find(suffix): a}

    down = np.array([0.0, 0.0, -1.0])
    lat = np.array([0.0, 1.0, 0.0])
    neck = base("/head")[:3, 3]
    trunk = ["pelvis", "lumbar", "thorax"]
    lengths = np.array([segments[k]["volume"]["dimensions_m"][0] for k in trunk])
    transforms = [np.eye(4), child("/middle_trunk")]
    transforms.append(child("/upper_trunk") @ transforms[-1])
    height = (np.linalg.inv(transforms[-1]) @ np.r_[neck, 1])[:3]
    for k, n, a, t in zip(
        trunk,
        ["/pelvis", "/middle_trunk", "/upper_trunk"],
        transforms,
        lengths.cumsum() / lengths.sum(),
        strict=True,
    ):
        add(k, n, a @ _frame(height * t, -height, lat))
    head = segments["head"]
    tilt = np.radians(head["head_body_frame"]["cerv_to_vert_tilt_forward_deg"])
    axis = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    add("head", "/head", _frame(axis * head["volume"]["dimensions_m"][0], -axis, lat))
    for side in "lr":
        prefix = side + "_"
        cap = side.upper()
        clav = f"Hubto{cap}S/clavicle"
        frames["thorax"][find(clav)] = (
            child(clav) @ frames["thorax"][find("/upper_trunk")]
        )
        arm = _frame(np.zeros(3), down, lat)
        add(prefix + "upper_arm", cap + "UpperArm/upper_arm", arm)
        parent = segments[prefix + "forearm"][variant]
        fore = _checked(parent, parent["parts"])
        distal = cap + "LowerForearm/forearm_distal"
        prox = (
            "Left Elbow Joint/Spherical Solid/forearm_proximal"
            if side == "l"
            else "Right Elbow Joint/Spherical Solid1/forearm_proximal"
        )
        add(prefix + "proximal", prox, arm, fore["proximal"])
        add(prefix + "distal", distal, child(distal) @ arm, fore["distal"])
        hand = cap + "Hand"
        link = hand + "Standoff"
        closure = spec["closure"]
        to_link = (
            np.eye(4)
            if side == "l"
            else _rigid(closure["placement_a"])
            @ np.linalg.inv(_rigid(closure["placement_b"]))
        )
        wrist = (np.linalg.inv(to_link) @ follower(hand if side == "l" else link))[
            :3, 3
        ]
        grip = next(
            s for b in spec["bodies"] for s in b["solids"] if s["name"] == find(hand)
        )
        a = _frame(wrist, _rigid(grip["placement"])[:3, 3] - wrist, lat)
        add(prefix + "hand", hand, a)
        frames[prefix + "hand"][find(link)] = to_link @ a
        for key, n, end in [
            ("thigh", "femur_", "tibia_"),
            ("shank", "tibia_", "talus_"),
        ]:
            start = follower(n + side)[:3, 3]
            add(
                prefix + key,
                n + side,
                _frame(start, base(end + side)[:3, 3] - start, [0, 0, 1]),
            )
        foot = segments[prefix + "foot"]
        ankle = document["foot_landmarks_m"][side][1]
        heel = next(
            s for s in spec["contact"]["spheres"] if s["name"] == "heel_" + side
        )
        origin = np.array(heel["position_m"], dtype=float)
        origin[0] = -base("calcn_" + side)[0, 3] - ankle
        origin[1] += foot["volume"]["dimensions_m"][2] / 2 - heel["radius_m"]
        a = _frame(origin, np.array([1.0, 0.0, 0.0]), [0, 0, 1])
        parts = _foot_parts(foot, variant)
        for n, b in [
            ("talus", np.linalg.inv(child("calcn_" + side)) @ a),
            ("calcn", a),
            ("toes", child("toes_" + side) @ a),
        ]:
            add(prefix + n, n + "_" + side, b, parts[n])
    expected = document["body_mass_kg" if variant == "prior" else "volume_total_kg"]
    return apply_segments(spec, targets, frames, expected)
