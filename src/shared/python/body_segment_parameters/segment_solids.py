"""Population-scaled male segment priors and equal-mass volume alternatives."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row
from src.shared.python.hand_size import BREADTH_OVER_LENGTH_MALE
from src.shared.python.model_appearance.foot import BREADTH_OVER_LENGTH
from src.shared.python.model_appearance.pelvis_width import HIP_BREADTH_STATURE_FRACTION
from src.shared.python.model_generation.inertia.primitives import combine_inertias

Record = dict[str, Any]
_ROWS = {
    "pelvis": "lpt_omph_midh",
    "lumbar": "mpt_xyph_omph",
    "thorax": "upt_cerv_xyph",
    "head": "head_vert_cerv",
    "upper_arm": "upper_arm_sjc_ejc",
    "forearm": "forearm_ejc_wjc",
    "hand": "hand_wjc_dac3",
    "thigh": "thigh_hjc_kjc",
    "shank": "shank_kjc_ajc",
    "foot": "foot_heel_ttip",
}
_DENSITY = 1000.0  # SI water-equivalent sensitivity model
_KEYS = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
_TENSOR = "inertia_com_kg_m2"


def _record(mass: float, z: float, moments: Any) -> Record:
    values = np.asarray(moments)
    if (
        not np.isfinite([mass, z, *values]).all()
        or mass <= 0
        or min(values) <= 0
        or 2 * max(values) > sum(values)
    ):
        raise ValueError("nonphysical segment")
    return {"mass_kg": mass, "com_m": [0.0, 0.0, z], _TENSOR: np.diag(values).tolist()}


def check_parts(parent: Record) -> None:
    """Check central tensors in the common parent basis and origin."""
    parts = list(parent["parts"].values())
    mass = sum(p["mass_kg"] for p in parts)
    com = sum(p["mass_kg"] * np.array(p["com_m"]) for p in parts) / mass
    items = []
    for part in parts:
        tensor = np.asarray(part[_TENSOR])
        if not np.allclose(tensor, tensor.T):
            raise ValueError("asymmetric tensor")
        values = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        items.append(
            (
                dict(zip(_KEYS, values, strict=True)),
                part["mass_kg"],
                tuple(part["com_m"]),
            )
        )
    total = combine_inertias(items)
    expected = np.asarray(parent[_TENSOR])
    actual = np.array([total[k] for k in _KEYS])
    dimensions = parent.get("dimensions_m")
    if dimensions:
        segment_length = float(dimensions[0])
    elif parts:
        coords = np.array([part["com_m"] for part in parts] + [parent["com_m"]])
        segment_length = float(np.max(coords.max(axis=0) - coords.min(axis=0)))
    else:
        segment_length = 0.0
    scaled_atol = 1e-10 * segment_length if segment_length > 0 else 1e-10
    rounding_floor = (
        8
        * np.finfo(float).eps
        * max(1.0, float(np.abs(np.asarray(parent["com_m"], dtype=float)).max()))
    )
    com_atol = max(scaled_atol, rounding_floor)
    if not (
        math.isclose(mass, parent["mass_kg"], rel_tol=1e-9)
        and np.allclose(com, parent["com_m"], atol=com_atol, rtol=0)
        and np.allclose(
            actual,
            expected[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
            rtol=0.001,
            atol=1e-12,
        )
    ):
        raise ValueError("segment recombination failed")


def check_talus(part: Record) -> None:
    """Reject incompatible central inertia or density for the ankle plug."""
    length, width, depth = part["dimensions_m"]
    density = part["mass_kg"] / (math.pi * width * depth * length / 4)
    expected = _ellipse_moments(part["mass_kg"], depth, width, length)
    if not 900 <= density <= 1200 or not np.allclose(
        part[_TENSOR], np.diag(expected), rtol=0.001, atol=1e-12
    ):
        raise ValueError("inconsistent talus cylinder")


def _ellipse_moments(mass: float, depth: float, width: float, length: float) -> Any:
    variance = np.array([depth**2 / 16, width**2 / 16, length**2 / 12])
    return mass * (variance.sum() - variance)


def _slice(dim: list[float], lo: float, hi: float) -> Record:
    """Integrate elliptic discs exactly for linear area, using Gauss quadrature."""
    length, w0, d0, w1, d1 = dim
    nodes, weights = np.polynomial.legendre.leggauss(3)
    t = lo + (hi - lo) * (nodes + 1) / 2
    width = np.sqrt(w0**2 + (w1**2 - w0**2) * t)
    depth = d0 + (d1 - d0) * t if w0 == w1 else np.sqrt(d0**2 + (d1**2 - d0**2) * t)
    dm = _DENSITY * math.pi * width * depth * length * (hi - lo) * weights / 8
    mass = float(dm.sum())
    z = float(dm @ (t * length) / mass)
    second = np.array(
        [dm @ (depth**2 / 16), dm @ (width**2 / 16), dm @ ((t * length - z) ** 2)]
    )
    return _record(mass, z, second.sum() - second)


def _foot(volume: Record, landmarks: tuple[float, float, float]) -> None:
    """Remove a concentric ankle core from the rear foot, preserving all moments."""
    span, ankle, mtp = landmarks
    dim = volume["dimensions_m"]
    length, width, d0, _, d1 = dim
    if not 0 < ankle - span / 2 < ankle + span / 2 < mtp < length or span > width:
        raise ValueError("invalid foot landmarks")
    # Fixed foot coefficients decrease depth toward the toe: this end is shallowest.
    depth = d0 + (d1 - d0) * (ankle + span / 2) / length
    mass = _DENSITY * math.pi * span**2 * depth / 4
    talus = _record(mass, ankle, _ellipse_moments(mass, depth, span, span))
    talus["dimensions_m"] = [span, span, depth]
    check_talus(talus)
    rear = _slice(dim, 0, mtp / length)
    rest = rear["mass_kg"] - mass
    z = (rear["mass_kg"] * rear["com_m"][2] - mass * ankle) / rest
    shift = mass * (ankle - z) ** 2 - rear["mass_kg"] * (rear["com_m"][2] - z) ** 2
    moments = np.diag(rear[_TENSOR]) - np.diag(talus[_TENSOR]) - [shift, shift, 0]
    volume["parts"] = {
        "talus": talus,
        "calcn": _record(rest, z, moments),
        "toes": _slice(dim, mtp / length, 1),
    }
    volume["mtp_m"] = mtp
    check_parts(volume)


def _forearm(volume: Record, prior: Record) -> None:
    """Keep slice masses and centroids and partition prior central variances."""
    dim = volume["dimensions_m"]
    parts = {"proximal": _slice(dim, 0, 0.5), "distal": _slice(dim, 0.5, 1)}
    volume["parts"] = parts
    check_parts(volume)
    between = sum(
        p["mass_kg"] * (p["com_m"][2] - prior["com_m"][2]) ** 2 for p in parts.values()
    )
    internal = np.diag(prior[_TENSOR]) - [between, between, 0]
    prior["parts"] = {
        name: _record(
            p["mass_kg"], p["com_m"][2], internal * p["mass_kg"] / prior["mass_kg"]
        )
        for name, p in parts.items()
    }
    check_parts(prior)


def build_segments(
    stature_m: float, body_kg: float, feet: Mapping[str, tuple[float, float, float]]
) -> dict[str, Record]:
    """Return both segment variants using body-only mass and foot landmarks in m.

    ``feet`` must map both ``l`` and ``r`` to ankle span, heel-to-ankle and
    heel-to-MTP distances. Reject non-mappings with ``TypeError`` and missing
    sides with ``ValueError`` before building any segments.
    """
    if isinstance(stature_m, (bool, np.bool_)) or isinstance(body_kg, (bool, np.bool_)):
        raise TypeError("stature_m and body_kg must not be bool")
    if not np.isfinite([stature_m, body_kg]).all() or min(stature_m, body_kg) <= 0:
        raise ValueError("invalid anthropometry")
    if not isinstance(feet, Mapping):
        raise TypeError("feet must be a mapping with 'l' and 'r' landmarks")
    if not all(side in feet for side in ("l", "r")):
        raise ValueError("feet must contain both 'l' and 'r' landmarks")
    segments = {}
    for name, key in _ROWS.items():
        row = table4_row(key, "male")
        length = row.length_m * stature_m / row.stature_m
        mass = row.mass_fraction * body_kg
        area = mass / (_DENSITY * length)
        slope = 6 * (row.com_fraction - 0.5)
        breadth = {
            "hand": length * BREADTH_OVER_LENGTH_MALE,
            "foot": length * BREADTH_OVER_LENGTH,
            "pelvis": stature_m * HIP_BREADTH_STATURE_FRACTION,
            "lumbar": stature_m * HIP_BREADTH_STATURE_FRACTION,
            "thorax": stature_m * HIP_BREADTH_STATURE_FRACTION,
        }.get(name)
        dim = [length]
        for ratio in (1 - slope, 1 + slope):
            product = 4 * area * ratio / math.pi
            width = breadth or math.sqrt(product)
            dim.extend([width, product / width])
        for side in (
            ("l", "r")
            if name in {"upper_arm", "forearm", "hand", "thigh", "shank", "foot"}
            else ("",)
        ):
            prior = _record(
                mass,
                length * row.com_fraction,
                mass * (length * np.array(row.radii)) ** 2,
            )
            volume = _slice(dim, 0, 1)
            volume.update(dimensions_m=dim, density_kg_m3=_DENSITY)
            if name == "foot":
                _foot(volume, feet[side])
            if name == "forearm":
                _forearm(volume, prior)
            delta = np.diag(volume[_TENSOR]) / np.diag(prior[_TENSOR]) - 1
            segments[f"{side}_{name}" if side else name] = {
                "row": key,
                "origin": row.origin,
                "end": row.other,
                "volume": volume,
                "prior": prior,
                "relative_difference": delta.tolist(),
                "retain_both": bool(max(abs(delta)) > 0.2),
            }
    for variant in ("prior", "volume"):
        if abs(sum(s[variant]["mass_kg"] for s in segments.values()) - body_kg) > 0.01:
            raise ValueError("body mass closure failed")
    return segments
