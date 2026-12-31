"""Calibrate a body-path perturbation against projected backswing geometry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, validate_call
from scipy.interpolate import BSpline, make_interp_spline
from scipy.optimize import brentq

from src.shared.python.biomechanics.conventions import finite_scalar
from src.shared.python.swing_comparison.metrics import (
    KINEMATIC_SEGMENTS,
    KinematicSequenceMetrics,
)
from src.shared.python.swing_comparison.variation import (
    MAX_ABS_COORDINATE,
    MAX_ARC_LENGTH_SCALE,
    SwingVariationBundle,
)

Array: TypeAlias = NDArray[np.float64]


def _numeric(values: Array) -> Array:
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise ValueError("Expected real coordinates or times")
    return array.astype(float, copy=False)


@dataclass(frozen=True)
class ArcGeometry:
    """Forward kinematics and downswing segment peak order on the sample grid."""

    grip_m: Array
    clubhead_m: Array
    sequence: KinematicSequenceMetrics

    def arcs(self, time_s: Array, top: int) -> tuple[float, float]:
        """Measure both 3D polylines up to and including the top."""
        seq = self.sequence
        if (
            not isinstance(seq, KinematicSequenceMetrics)
            or seq.thorax_proxy == "unavailable"
        ):
            raise ValueError("Expected a measured downswing sequence")
        peaks = (seq.pelvis, seq.thorax, seq.lead_arm, seq.club)
        if any(
            peak.name != name
            or type(peak.peak_frame) is not int
            or not top <= peak.peak_frame < len(time_s)
            or peak.peak_time != time_s[peak.peak_frame]
            or finite_scalar(peak.peak_speed, "speed") <= 0
            for name, peak in zip(KINEMATIC_SEGMENTS, peaks, strict=True)
        ) or seq.order != tuple(
            p.name for p in sorted(peaks, key=lambda p: p.peak_frame)
        ):
            raise ValueError("Expected a complete downswing sequence")

        def length(points: Array) -> float:
            xyz = _numeric(points)
            if xyz.shape != (len(time_s), 3) or not np.isfinite(xyz).all():
                raise ValueError("Expected one finite XYZ point per sample")
            steps = np.diff(xyz[: top + 1], axis=0)
            arc = float(np.linalg.norm(steps, axis=1).sum())
            if not np.isfinite(arc) or arc <= 0:
                raise ValueError("Expected positive finite backswing travel")
            return arc

        return length(self.grip_m), length(self.clubhead_m)


@dataclass(frozen=True)
class ArcMorph:
    """Projected body samples and their C2 correction, without solved shaft data."""

    amplitude: float
    body_q: Array
    grip_arc_m: float
    clubhead_arc_m: float
    _pieces: tuple[BSpline, BSpline]

    def offset(self, time_s: Array, order: int = 0) -> Array:
        """Return the correction or its first/second physical-time derivative."""
        t = _numeric(time_s)
        if (
            t.ndim != 1
            or not np.isfinite(t).all()
            or type(order) is not int
            or order not in (0, 1, 2)
        ):
            raise ValueError("Expected finite times and derivative order 0, 1 or 2")
        result = np.zeros((t.size, self.body_q.shape[1]))
        for piece in self._pieces:
            inside = (t >= piece.t[0]) & (t <= piece.t[-1])
            result[inside] = piece(t[inside], nu=order)
        return result


def _refit(t: Array, delta: Array) -> BSpline:
    """Clamp both endpoint jets so adjacent pieces meet through acceleration."""
    zero = np.zeros(delta.shape[1])
    ends = [(1, zero), (2, zero)]
    # scipy-stubs omits the per-end lists of (order, vector) pairs.
    spline = make_interp_spline(t, delta, k=5, bc_type=(ends, ends))  # type: ignore[arg-type]
    endpoints = t[[0, -1]]
    if not np.allclose(spline(t), delta, rtol=0, atol=1e-10) or any(
        not np.allclose(spline(endpoints, nu=n), 0, atol=1e-8) for n in (1, 2)
    ):
        raise ValueError("Projected offset failed the C2 refit")
    return spline


@validate_call(config=ConfigDict(strict=True, allow_inf_nan=False))
def calibrate_arc(
    baseline: SwingVariationBundle,
    *,
    scale: Annotated[float, Field(gt=0, le=MAX_ARC_LENGTH_SCALE)],
    direction: tuple[float, ...],
    bracket: tuple[float, float],
    project: Callable[[Array], Array],
    measure: Callable[[Array], ArcGeometry],
) -> ArcMorph:
    """Solve for grip travel with deterministic closure and kinematics callbacks."""
    base = SwingVariationBundle.model_validate(baseline.model_dump(warnings=False))
    top, impact = base.top_index, base.impact_index
    if top is None or impact is None or bracket[0] >= bracket[1]:
        raise ValueError("Expected a usable baseline and increasing bracket")
    if scale == 1 and not bracket[0] <= 0 <= bracket[1]:
        raise ValueError("The neutral amplitude must lie inside the bracket")
    q = np.array([sample.body_q for sample in base.samples])
    if q.shape[1] != len(direction):
        raise ValueError("Direction must match the body coordinates")
    t = np.array([sample.time_s for sample in base.samples])
    p = np.array([sample.phase for sample in base.samples])
    u = np.interp(p, [0, p[top], p[impact]], [0, 1, 0])
    window = u**3 * (10 - 15 * u + 6 * u**2)
    change = np.outer(window, direction)

    def projected(path: Array) -> Array:
        result = _numeric(project(path.copy())).copy()
        if (
            result.shape != q.shape
            or not np.isfinite(result).all()
            or np.any(np.abs(result) > MAX_ABS_COORDINATE)
            or not np.array_equal(result[0], q[0])
            or not np.array_equal(result[impact:], q[impact:])
        ):
            raise ValueError("Invalid projection or moved address/impact anchors")
        return result

    def check_closure(path: Array) -> None:
        if not np.allclose(projected(path), path, rtol=0, atol=1e-10):
            raise ValueError("Grip closure is not a projection fixed point")

    check_closure(q)
    original = measure(q.copy())
    target = scale * original.arcs(t, top)[0]

    def candidate(a: float) -> Array:
        if not a:
            return q.copy()
        with np.errstate(over="ignore", invalid="ignore"):
            trial = q + a * change
        if not np.isfinite(trial).all():
            raise ValueError("Nonfinite body trial")
        return projected(trial)

    def residual(a: float) -> float:
        return measure(candidate(a)).arcs(t, top)[0] - target

    amplitude = 0.0 if scale == 1 else float(brentq(residual, *bracket))
    body = candidate(amplitude)
    delta = body - q
    pieces = (
        _refit(t[: top + 1], delta[: top + 1]),
        _refit(t[top : impact + 1], delta[top : impact + 1]),
    )
    check_closure(body)
    geometry = measure(body.copy())
    grip, club = geometry.arcs(t, top)
    if not np.isclose(grip, target, rtol=1e-8, atol=0):
        raise ValueError("Projected arc missed the target")
    if geometry.sequence.order != original.sequence.order:
        raise ValueError("Projection changed the downswing sequence")
    if np.any(np.abs(delta) > np.abs(delta[top]) + 1e-10):
        raise ValueError("Projected coordinate correction must peak at the top")
    body.setflags(write=False)
    return ArcMorph(amplitude, body, grip, club, pieces)
