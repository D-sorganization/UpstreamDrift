"""Measured club delivery in an address stance frame for optical swing reports."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from html import escape
from importlib.resources import files
from math import dist

import numpy as np

from .loaders._marker_clusters import CLUBHEAD_CLUSTER, GRIP_CLUSTER
from .turn_receipt import CaptureTurnInputs

Point = tuple[float, float, float]
STANCE = ("LAnkleOut", "RAnkleOut", "LToeIn", "RToeIn", "HeadTop")


@dataclass(frozen=True)
class ClubSample:
    """One observation. Speeds are preceding interval chord lengths per second."""

    index: int
    time_ms: float
    head: Point | None
    grip: Point | None
    span_m: float | None
    head_mps: float | None
    grip_mps: float | None


@dataclass(frozen=True)
class ClubDelivery:
    """Unresampled observations in metres, timed from the estimated impact."""

    impact_index: int
    gap_ms: float
    samples: tuple[ClubSample, ...]


def _sites(source: CaptureTurnInputs, count: int) -> dict[str, np.ndarray]:
    """Validate native Z-up marker arrays before computing the stance basis."""
    required = (*CLUBHEAD_CLUSTER, *GRIP_CLUSTER, *STANCE)
    sites = {}
    for key in required:
        if key not in source.markers:
            raise ValueError(f"Missing marker {key}")
        a = np.asarray(source.markers[key], dtype=float)
        if a.shape != (count, 3) or np.isinf(a).any():
            raise ValueError(
                f"Expected XYZ in metres or missing observations for {key}"
            )
        sites[key] = a
    return sites


def _basis(sites: dict[str, np.ndarray], index: int) -> tuple[np.ndarray, np.ndarray]:
    """Define X from left to right ankle in the horizontal plane. Keep Z up.

    Swapped ankles or a wrong up axis would turn the golfer around in every
    view, so both toes must lie forward of their ankles and the head above.
    """
    stance = np.array([sites[key][index] for key in STANCE])
    if not np.isfinite(stance).all():
        raise ValueError("Need visible ankle, toe and head markers at address")
    ankles, toes, head = stance[:2], stance[2:4], stance[4]
    across = (ankles[1] - ankles[0]) * [1, 1, 0]
    width = np.linalg.norm(across)
    if not 0.05 <= width <= 2:
        raise ValueError("Check stance width, marker units and up axis")
    across /= width
    up = np.array([0.0, 0.0, 1.0])
    forward = np.cross(up, across)
    if np.any((toes - ankles) @ forward <= 0) or head[2] <= ankles[:, 2].max():
        raise ValueError("Check up axis and left/right ankle labels at address")
    return ankles.mean(axis=0), np.column_stack((across, forward, up))


def _centres(
    sites: dict[str, np.ndarray],
    group: tuple[str, ...],
    basis: tuple[np.ndarray, np.ndarray],
) -> list[Point | None]:
    """Require all sites to prevent centroid migration when a marker drops out."""
    origin, axes = basis
    world = np.mean([sites[key] for key in group], axis=0)
    local = (world - origin) @ axes
    return [
        (float(x), float(y), float(z)) if valid else None
        for (x, y, z), valid in zip(local, np.isfinite(local).all(axis=1), strict=True)
    ]


def _speed(points: list[Point | None], i: int, dt: float, limit: float) -> float | None:
    """Return the prior interval's chord speed only when continuously observed."""
    if not i or dt > limit:
        return None
    a, b = points[i - 1], points[i]
    return None if a is None or b is None else dist(a, b) / dt


def delivery_data(source: CaptureTurnInputs) -> ClubDelivery:
    """Project complete head and grip clusters without smoothing or gap filling.

    Input follows capture_turn_inputs (seconds, metres, Z up). Timing and
    stance both reference explicit sample indices. Require at least one
    complete pair. A recording can have missing data at the impact estimate.
    """
    t = np.asarray(source.t, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all():
        raise ValueError("Need at least two finite recording times")
    steps = np.diff(t)
    if np.any(steps <= 0) or not np.isfinite(1000 * (t[-1] - t[0])):
        raise ValueError("Recording times must increase over a finite interval")
    address, impact = source.events.address_idx, source.events.impact_idx
    if (
        not all(
            isinstance(i, (int, np.integer)) and not isinstance(i, bool)
            for i in (address, impact)
        )
        or not 0 <= address <= impact < t.size
    ):
        raise ValueError("Address and estimated impact must index the recording")
    sites = _sites(source, t.size)
    basis = _basis(sites, address)
    heads = _centres(sites, CLUBHEAD_CLUSTER, basis)
    grips = _centres(sites, GRIP_CLUSTER, basis)
    limit = float(3 * np.median(steps))
    rows = []
    for i, (head, grip) in enumerate(zip(heads, grips, strict=True)):
        dt = float(steps[i - 1]) if i else 0.0
        span = None if head is None or grip is None else dist(head, grip)
        rows.append(
            ClubSample(
                index=i,
                time_ms=float(1000 * (t[i] - t[impact])),
                head=head,
                grip=grip,
                span_m=span,
                head_mps=_speed(heads, i, dt, limit),
                grip_mps=_speed(grips, i, dt, limit),
            )
        )
    if not any(r.span_m is not None for r in rows):
        raise ValueError("Need at least one simultaneous head and grip observation")
    return ClubDelivery(int(impact), limit * 1000, tuple(rows))


def delivery_html(trials: Mapping[str, CaptureTurnInputs]) -> str:
    """Build an offline strobe report. Only club observations and labels leave Python."""
    if not trials or any(not isinstance(k, str) or not k.strip() for k in trials):
        raise ValueError("Provide at least one named recording")
    data = [{"name": k, **asdict(delivery_data(v))} for k, v in trials.items()]
    body = escape(json.dumps(data, allow_nan=False, separators=(",", ":")))
    template = (
        files(__package__).joinpath("delivery_strobe.html").read_text(encoding="utf-8")
    )
    script = template.split("<script>", 1)[1].split("</script>", 1)[0]
    policy = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
    return template.replace("@@policy@@", policy).replace("@@trials@@", body)
