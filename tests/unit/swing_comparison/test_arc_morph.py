"""Projected backswing calibration and continuity checks for #17873."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from src.shared.python.swing_comparison.arc_morph import ArcGeometry, calibrate_arc
from src.shared.python.swing_comparison.metrics import (
    KINEMATIC_SEGMENTS as ORDER,
    KinematicSequenceMetrics,
    SegmentKinematicPeak,
)
from src.shared.python.swing_comparison.variation import SwingVariationBundle

pytestmark = pytest.mark.unit
Array: TypeAlias = NDArray[np.float64]
PHASE = np.array([0, 0.08, 0.25, 0.4, 0.5, 0.58, 0.65, 0.75, 0.8, 1])
TIME = np.where(PHASE <= 0.5, 1.4 * PHASE, PHASE + 0.2)
X = np.where(PHASE <= 0.5, 2 * PHASE, (0.8 - PHASE) / 0.3)
Q = np.column_stack((X, X))


def baseline() -> SwingVariationBundle:
    path = Path(__file__).with_name("fixtures") / "variation_v1.json"
    data = json.loads(path.read_text())
    data.update(top_index=4, impact_index=8, arc_length_scale=1.0)
    data["samples"] = [
        dict(data["samples"][0], phase=p, time_s=t, body_q=q.tolist())
        for p, t, q in zip(PHASE, TIME, Q, strict=True)
    ]
    return SwingVariationBundle.model_validate_json(json.dumps(data))


def project(q: Array) -> Array:
    # A two-coordinate grip constraint halves a unilateral correction.
    return np.repeat(q.mean(axis=1, keepdims=True), 2, axis=1)


def sequence(order: tuple[str, ...] = ORDER) -> KinematicSequenceMetrics:
    def peak(name: str) -> SegmentKinematicPeak:
        i = 4 + order.index(name)
        return SegmentKinematicPeak(name, 100.0, float(TIME[i]), i)

    return KinematicSequenceMetrics(
        peak("pelvis"),
        peak("thorax"),
        peak("lead_arm"),
        peak("club"),
        order=order,
        is_proximal_to_distal=order == ORDER,
        thorax_proxy="shoulder_line",
    )


def measure(q: Array) -> Any:
    x, y = q.T
    z = np.zeros_like(x)
    return ArcGeometry(
        np.column_stack((x**2, z, z)), np.column_stack((z, y, z)), sequence()
    )


def solve(scale: float = 1.12, **kwargs: Any) -> Any:
    options: dict[str, Any] = {
        "direction": (1.0, 0.0),
        "bracket": (-0.5, 0.5),
        "project": project,
        "measure": measure,
    }
    return calibrate_arc(baseline(), scale=scale, **(options | kwargs))


@pytest.mark.parametrize("scale", [0.88, 1.0, 1.12])
def test_calibrates_projected_grip_and_reports_club_separately(scale: float) -> None:
    result = solve(scale)
    assert result.amplitude == pytest.approx(2 * (np.sqrt(scale) - 1), abs=1e-10)
    assert result.grip_arc_m == pytest.approx(scale)
    assert result.clubhead_arc_m == pytest.approx(np.sqrt(scale))
    q = result.body_q
    np.testing.assert_array_equal(q[[0, 8, 9]], Q[[0, 8, 9]])
    np.testing.assert_array_equal(project(q), q)
    np.testing.assert_allclose(result.offset(TIME), q - Q, atol=1e-12)
    assert np.argmax(q[:, 0]) == 4
    if scale == 1:
        np.testing.assert_array_equal(q, Q)


def test_quintic_window_and_c2_refit_use_phase_and_seconds_respectively() -> None:
    result = solve()
    half = result.amplitude / 2
    u = PHASE[1] / PHASE[4]
    assert result.body_q[1, 0] - Q[1, 0] == pytest.approx(
        half * u**3 * (10 - 15 * u + 6 * u**2)
    )
    assert result.body_q[6, 0] - Q[6, 0] == pytest.approx(half / 2)
    for i in (0, 4, 8, 9):
        for order in range(3):
            times = TIME[i] + np.array([-1e-11, 0.0, 1e-11])
            expected = half if i == 4 and order == 0 else 0.0
            np.testing.assert_allclose(result.offset(times, order), expected, atol=1e-7)


def test_rejects_changed_downswing_order_after_projection() -> None:
    def reordered(q: Array) -> Any:
        order = ORDER if q[4, 0] == 1 else ORDER[::-1]
        return replace(measure(q), sequence=sequence(order))

    with pytest.raises(ValueError, match="sequence"):
        solve(measure=reordered)


@pytest.mark.parametrize(
    "fault", ["nan", "shape", "address", "impact", "finish", "closure"]
)
def test_bad_projection_cannot_survive_calibration(fault: str) -> None:
    def bad(q: Array) -> Array:
        out = project(q)
        if np.array_equal(q, Q):
            return out
        if fault == "shape":
            return out[:-1]
        if fault == "nan":
            out[2] = np.nan
        elif fault == "closure":
            out[3] += 0.001
        else:
            out[{"address": 0, "impact": 8, "finish": 9}[fault]] += 0.01
        return out

    with pytest.raises(ValueError, match="projection|closure"):
        solve(project=bad)


@pytest.mark.parametrize(
    "fault", ["grip", "club", "zero", "order", "missing", "clock", "bool"]
)
def test_invalid_geometry_is_not_a_solution(fault: str) -> None:
    def bad(q: Array) -> Any:
        frame = measure(q)
        if fault == "order":
            return type(frame)(frame.grip_m, frame.clubhead_m, ("club",) * 4)
        if fault in {"missing", "clock"}:
            field = "peak_time" if fault == "clock" else "peak_speed"
            peak = replace(frame.sequence.pelvis, **{field: 0.0})
            return replace(frame, sequence=replace(frame.sequence, pelvis=peak))
        if fault == "bool":
            return replace(frame, grip_m=frame.grip_m > 0)
        if fault == "grip":
            frame.grip_m[2] = np.nan
        elif fault == "club":
            frame.clubhead_m[-1] = np.inf
        else:
            frame.grip_m[:] = 0
        return frame

    with pytest.raises(ValueError):
        solve(1.0, measure=bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": True},
        {"scale": 0},
        {"scale": float("nan")},
        {"direction": (1,)},
        {"direction": (np.inf, 0)},
        {"bracket": (0.1, -0.1)},
        {"bracket": (0, 0.01)},
        {"bracket": (0, np.inf)},
    ],
)
def test_invalid_or_unreachable_requests_fail_closed(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        solve(**kwargs)


def test_discontinuous_projection_cannot_fake_a_root() -> None:
    def jump(q: Array) -> Array:
        out = project(q)
        if out[4, 0] > 1:
            out[4] = 1.4
        return out

    with pytest.raises(ValueError, match="target"):
        solve(project=jump)


def test_reused_projector_storage_does_not_alias_the_returned_path() -> None:
    buffer = np.empty_like(Q)

    def reuse(q: Array) -> Array:
        buffer[:] = project(q)
        return buffer

    result = solve(project=reuse)
    buffer[:] = 0
    np.testing.assert_allclose(result.body_q, Q + result.offset(TIME), atol=1e-12)


def test_curved_grip_travel_is_neither_displacement_nor_full_swing_length() -> None:
    def curved(q: Array) -> Any:
        geometry = measure(q)
        x = q[:, 0]
        geometry.grip_m[:] = np.column_stack((np.cos(x), np.sin(x), x))
        return geometry

    def length(x: Array) -> float:
        steps = np.diff(x[:5])
        return float(np.sqrt(4 * np.sin(steps / 2) ** 2 + steps**2).sum())

    result = solve(measure=curved)
    assert result.grip_arc_m == pytest.approx(1.12 * length(X))
    assert result.grip_arc_m == pytest.approx(length(result.body_q[:, 0]))


def test_neutral_request_cannot_escape_its_amplitude_bracket() -> None:
    with pytest.raises(ValueError, match="bracket"):
        solve(scale=1.0, bracket=(0.01, 0.25))


def test_nonfinite_trial_never_reaches_the_model() -> None:
    def checked(q: Array) -> Array:
        assert np.isfinite(q).all()
        return project(q)

    with pytest.raises(ValueError, match="trial"):
        solve(direction=(1e308, 0), bracket=(-10, 10), project=checked)


def test_idempotent_closure_cannot_move_the_peak_past_the_top() -> None:
    def late(q: Array) -> Array:
        out = project(q)
        out[6] = Q[6] + 2 * (out[4] - Q[4])
        return out

    with pytest.raises(ValueError, match="top"):
        solve(project=late)


@pytest.mark.parametrize("order", [True, 1.0, -1, 3])
def test_derivatives_require_an_integer_order(order: Any) -> None:
    with pytest.raises(ValueError, match="order"):
        solve().offset(TIME, order)
