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


_DOWN = np.array([0.0, 0.0, -1.0])
_LATERAL = np.array([0.0, 1.0, 0.0])
_TRUNK = ("pelvis", "lumbar", "thorax")


def _lengths(values: Any, minimum: int) -> None:
    a = np.asarray(values)
    if (
        a.ndim != 1
        or a.size < minimum
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
        or np.any(a <= 0)
    ):
        raise ValueError("invalid lengths")


def _validate_record(record: Record, parts: set[str] | None = None) -> None:
    if not isinstance(record["mass_kg"], (float, int)) or isinstance(
        record["mass_kg"], bool
    ):
        raise ValueError("invalid mass")
    _moments(record, np.eye(4))
    if parts:
        if record["parts"].keys() != parts:
            raise ValueError("invalid partition names")
        for part in record["parts"].values():
            _validate_record(part)


def _validate_document(document: Record, variant: str) -> None:
    """Check all records needed by the selected mapping before articulation."""
    total = "body_mass_kg" if variant == "prior" else "volume_total_kg"
    try:
        _lengths([document[total]], 1)
        segments = document["segments"]
        for key in (*_TRUNK, "head"):
            _lengths(segments[key]["volume"]["dimensions_m"], 1)
            _validate_record(segments[key][variant])
        tilt = segments["head"]["head_body_frame"]["cerv_to_vert_tilt_forward_deg"]
        if isinstance(tilt, bool) or not -90 < tilt < 90:
            raise ValueError("head axis must point upward")
        for side in "lr":
            landmarks = document["foot_landmarks_m"][side]
            _lengths(landmarks, 3)
            if len(landmarks) != 3 or landmarks[1] >= landmarks[2]:
                raise ValueError("invalid foot landmarks")
            for name in ("upper_arm", "hand", "thigh", "shank"):
                _validate_record(segments[f"{side}_{name}"][variant])
            forearm = segments[f"{side}_forearm"][variant]
            _validate_record(forearm, {"proximal", "distal"})
            foot = segments[f"{side}_foot"]
            _lengths(foot["volume"]["dimensions_m"], 3)
            _validate_record(foot["volume"], {"talus", "calcn", "toes"})
            _validate_record(foot["prior"])
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid document: {exc}") from exc


class _Articulation:
    """Landmark lookup and target collection over a neutral-pose spec."""

    def __init__(self, spec: Record) -> None:
        self.spec = spec
        self._joints = {j["child"]: j for j in spec["joints"]}
        self._solids = {s["name"]: s for b in spec["bodies"] for s in b["solids"]}
        self._owners = {
            s["name"]: b["name"] for b in spec["bodies"] for s in b["solids"]
        }
        self.targets: Record = {}
        self.frames: Record = {}

    def find(self, suffix: str) -> str:
        """Return the one solid name ending in ``suffix``, else ``ValueError``."""
        matches = [n for n in self._owners if n.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"ambiguous or missing landmark {suffix}")
        return matches[0]

    def placement(self, suffix: str) -> Any:
        """Return the placement of the landmark solid."""
        return _rigid(self._solids[self.find(suffix)]["placement"])

    def _joint(self, suffix: str) -> Record:
        return self._joints[self._owners[self.find(suffix)]]

    def base(self, suffix: str) -> Any:
        """Return the parent-to-base transform of the landmark's joint."""
        return _rigid(self._joint(suffix)["parent_to_base"])

    def follower(self, suffix: str) -> Any:
        """Return the child-to-follower transform of the landmark's joint."""
        return _rigid(self._joint(suffix)["child_to_follower"])

    def child(self, suffix: str) -> Any:
        """Return the zero-pose parent-to-child transform."""
        return self._child_frame(self._joint(suffix))

    @staticmethod
    def _child_frame(joint: Record) -> Any:
        return _rigid(joint["child_to_follower"]) @ np.linalg.inv(
            _rigid(joint["parent_to_base"])
        )

    def from_pelvis(self, suffix: str) -> Any:
        """Compose each intervening joint once, independent of solid count."""
        root = self._owners[self.find("/pelvis")]
        body = self._owners[self.find(suffix)]
        transform = np.eye(4)
        seen: set[str] = set()
        while body != root:
            if body in seen or body not in self._joints:
                raise ValueError("invalid trunk parent chain")
            seen.add(body)
            joint = self._joints[body]
            transform = transform @ self._child_frame(joint)
            body = joint["parent"]
        return transform

    def add(self, key: str, suffix: str, frame: Any, target: Record) -> None:
        """Record the target segment and its frame under ``key``."""
        self.targets[key] = target
        self.frames[key] = {self.find(suffix): frame}

    def link(self, key: str, suffix: str, frame: Any) -> None:
        """Deduct the retained solid ``suffix`` from target ``key``."""
        self.frames[key][self.find(suffix)] = frame


def _map_trunk_and_head(art: _Articulation, segments: Record, variant: str) -> None:
    head_frame = art.from_pelvis("/head")
    height = np.linalg.solve(head_frame, art.follower("/head"))[:3, 3]
    lengths = np.array([segments[k]["volume"]["dimensions_m"][0] for k in _TRUNK])
    for key, suffix, fraction in zip(
        _TRUNK,
        ["/pelvis", "/middle_trunk", "/upper_trunk"],
        lengths.cumsum() / lengths.sum(),
        strict=True,
    ):
        frame = _frame(height * fraction, -height, _LATERAL)
        art.add(key, suffix, art.from_pelvis(suffix) @ frame, segments[key][variant])
        if key == "lumbar":
            link = "UpperTorsoBase/joint"
            art.link(key, link, art.from_pelvis(link) @ frame)
    head = segments["head"]
    tilt = np.radians(head["head_body_frame"]["cerv_to_vert_tilt_forward_deg"])
    axis = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    length = head["volume"]["dimensions_m"][0]
    art.add("head", "/head", _frame(axis * length, -axis, _LATERAL), head[variant])


def _map_hand(art: _Articulation, segments: Record, side: str, variant: str) -> None:
    hand = side.upper() + "Hand"
    link = hand + "Standoff"
    closure = art.spec["closure"]
    to_link = (
        np.eye(4)
        if side == "l"
        else _rigid(closure["placement_a"])
        @ np.linalg.inv(_rigid(closure["placement_b"]))
    )
    follower = art.follower(hand if side == "l" else link)
    wrist = (np.linalg.inv(to_link) @ follower)[:3, 3]
    frame = _frame(wrist, art.placement(hand)[:3, 3] - wrist, _LATERAL)
    art.add(side + "_hand", hand, frame, segments[side + "_hand"][variant])
    art.link(side + "_hand", link, to_link @ frame)


def _map_arm(art: _Articulation, segments: Record, side: str, variant: str) -> None:
    cap = side.upper()
    clavicle = f"Hubto{cap}S/clavicle"
    thorax = art.frames["thorax"][art.find("/upper_trunk")]
    art.link("thorax", clavicle, art.child(clavicle) @ thorax)
    arm = _frame(np.zeros(3), _DOWN, _LATERAL)
    upper = segments[side + "_upper_arm"][variant]
    art.add(side + "_upper_arm", cap + "UpperArm/upper_arm", arm, upper)
    parent = segments[side + "_forearm"][variant]
    fore = _checked(parent, parent["parts"])
    distal = cap + "LowerForearm/forearm_distal"
    proximal = (
        "Left Elbow Joint/Spherical Solid/forearm_proximal"
        if side == "l"
        else "Right Elbow Joint/Spherical Solid1/forearm_proximal"
    )
    art.add(side + "_proximal", proximal, arm, fore["proximal"])
    art.add(side + "_distal", distal, art.child(distal) @ arm, fore["distal"])
    _map_hand(art, segments, side, variant)


def _map_leg(art: _Articulation, document: Record, side: str, variant: str) -> None:
    segments = document["segments"]
    limbs = [("thigh", "femur_", "tibia_"), ("shank", "tibia_", "talus_")]
    for key, name, end in limbs:
        start = art.follower(name + side)[:3, 3]
        axis = art.base(end + side)[:3, 3] - start
        target = segments[f"{side}_{key}"][variant]
        art.add(f"{side}_{key}", name + side, _frame(start, axis, [0, 0, 1]), target)
    foot = segments[side + "_foot"]
    ankle = document["foot_landmarks_m"][side][1]
    spheres = art.spec["contact"]["spheres"]
    heel = next(s for s in spheres if s["name"] == "heel_" + side)
    origin = np.array(heel["position_m"], dtype=float)
    origin[0] = -art.base("calcn_" + side)[0, 3] - ankle
    origin[1] += foot["volume"]["dimensions_m"][2] / 2 - heel["radius_m"]
    a = _frame(origin, np.array([1.0, 0.0, 0.0]), [0, 0, 1])
    parts = _foot_parts(foot, variant)
    for name, frame in [
        ("talus", np.linalg.inv(art.child("calcn_" + side)) @ a),
        ("calcn", a),
        ("toes", art.child("toes_" + side) @ a),
    ]:
        art.add(f"{side}_{name}", f"{name}_{side}", frame, parts[name])


def map_golfer(spec: Record, document: Record, variant: str) -> Record:
    """Return a new flexible-club spec with table or independent volume masses.

    ``document`` holds ``segments`` (per-segment ``volume`` and ``prior``
    records, plus ``head.head_body_frame``), ``foot_landmarks_m`` per side and
    the target total, ``body_mass_kg`` (prior) or ``volume_total_kg`` (volume).

    Raises:
        ValueError: unknown variant, incomplete document, missing landmark or
            inconsistent mass properties.
    """
    if variant not in {"volume", "prior"}:
        raise ValueError("unknown variant")
    _validate_document(document, variant)
    segments = document["segments"]
    art = _Articulation(spec)
    _map_trunk_and_head(art, segments, variant)
    for side in "lr":
        _map_arm(art, segments, side, variant)
        _map_leg(art, document, side, variant)
    expected = document["body_mass_kg" if variant == "prior" else "volume_total_kg"]
    return apply_segments(spec, art.targets, art.frames, expected)
