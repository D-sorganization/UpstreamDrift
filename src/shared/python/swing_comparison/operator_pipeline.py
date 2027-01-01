"""Base-to-distal family composition before flexible-head delivery (#17885)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from .face_rotation import apply_face_rotation, default_hitting_zone
from .lateral_shift import (
    BalanceReport,
    ShiftEvidence,
    apply_lateral_shift,
    evaluate_balance,
)
from .operator_phase import TARGET_LINE, Array, SwingPhases, finite_array, unit_axis
from .plane_tilt import apply_plane_tilt, pose_targets
from .swing_family import AchievedParams, SwingFamilySpec
from .wrist_lag import apply_wrist_lag, measure_lag

OPERATOR_PIPELINE_VERSION = "1.0"
_MIN_EXCURSION = 1e-12  # metres or radians


@dataclass(frozen=True, slots=True)
class SwingChannels:
    """World pelvis and grip center, grip frame and continuous arm angles."""

    pelvis_m: Array
    grip_m: Array
    grip_frames: Array
    ulnar_deviation_rad: Array
    forearm_rad: Array

    def checked(
        self, grid: SwingPhases, baseline: SwingChannels | None = None
    ) -> SwingChannels:
        """Isolate mutable solver buffers and verify address and impact."""
        n = grid.phase.size
        points, frames = pose_targets(grid, self.grip_m, self.grip_frames)
        result = SwingChannels(
            finite_array(self.pelvis_m, (n, 3)).copy(),
            points.copy(),
            frames.copy(),
            finite_array(self.ulnar_deviation_rad, (n,)).copy(),
            finite_array(self.forearm_rad, (n,)).copy(),
        )
        if baseline is not None:
            anchors = [0, grid.impact]
            for name in self.__dataclass_fields__:
                if not np.allclose(
                    getattr(result, name)[anchors],
                    getattr(baseline, name)[anchors],
                    atol=1e-10,
                    rtol=0,
                ):
                    raise ValueError(f"Provider moved {name} at address or impact")
        return result


def parameter_deltas(
    requested: SwingFamilySpec,
    achieved: AchievedParams | None,
    *,
    achieved_retiming_alpha: float | None = None,
) -> dict[str, float | None]:
    """Return achieved minus requested, with nulls for unavailable comparisons."""
    measured = achieved.model_dump() if achieved is not None else {}
    if achieved_retiming_alpha is not None:
        alpha = float(finite_array(achieved_retiming_alpha, ()))
        if alpha <= 0 or achieved is None:
            raise ValueError("A positive measured alpha needs a completed run")
        measured["tempo_scale"] = alpha
    measured["target_chs_mph"] = measured.get("achieved_chs_mph")
    result: dict[str, float | None] = {}
    for name, value in requested.model_dump(exclude={"club", "shaft_model"}).items():
        actual = measured.get(name)
        delta = None if value is None or actual is None else actual - value
        if delta is not None and name == "plane_tilt_deg":
            delta = math.remainder(delta, 360)
        if delta is not None and not math.isfinite(delta):
            raise ValueError("Non-finite parameter difference")
        result[name] = delta
    return result


@dataclass(frozen=True, slots=True)
class OperatorResult:
    channels: SwingChannels
    requested_params: SwingFamilySpec
    achieved_params: AchievedParams
    balance: BalanceReport | None
    operator_pipeline_version: str = OPERATOR_PIPELINE_VERSION

    @property
    def deltas(self) -> dict[str, float | None]:
        """Achieved-minus-requested parameter deltas (None when unmeasured)."""
        return parameter_deltas(self.requested_params, self.achieved_params)


def _measure(
    grid: SwingPhases, base: SwingChannels, path: SwingChannels, axis: Array
) -> AchievedParams:
    top, hit = grid.top, grid.impact

    def travel(p: SwingChannels) -> float:
        return float((p.pelvis_m[top] - p.pelvis_m[0]) @ axis)

    def arc(p: SwingChannels) -> float:
        steps = np.diff(p.grip_m[: top + 1], axis=0)
        return float(np.linalg.norm(steps, axis=1).sum())

    def radial(p: SwingChannels) -> Array:
        v = p.grip_m[top] - p.grip_m[hit]
        return v - axis * (v @ axis)

    def ratio(actual: float, reference: float) -> float | None:
        return actual / reference if abs(reference) > _MIN_EXCURSION else None

    a, b = radial(base), radial(path)
    tilt = None
    if min(float(np.linalg.norm(a)), float(np.linalg.norm(b))) > _MIN_EXCURSION:
        tilt = math.degrees(math.atan2(axis @ np.cross(a, b), a @ b))
    start, end = default_hitting_zone(grid)
    inside = (grid.phase >= start) & (grid.phase <= end)
    before = np.diff(base.forearm_rad[inside])
    after = np.diff(path.forearm_rad[inside])
    # Least-squares scale of angular increments inside the plateau only.
    face = None
    if np.linalg.norm(before) > _MIN_EXCURSION:
        face = float((before @ after) / (before @ before))
    lag = measure_lag(grid, base.ulnar_deviation_rad, path.ulnar_deviation_rad)
    return AchievedParams(
        **lag.model_dump(exclude_none=True),
        lateral_shift_scale=ratio(travel(path), travel(base)),
        arc_length_scale=ratio(arc(path), arc(base)),
        plane_tilt_deg=tilt,
        face_rotation_scale=face,
    )


def compose_operators(
    phases: SwingPhases,
    baseline: SwingChannels,
    spec: SwingFamilySpec,
    *,
    project: Callable[[SwingChannels], SwingChannels],
    calibrate_arc: Callable[[SwingChannels, float], SwingChannels] | None = None,
    target_line: ArrayLike = TARGET_LINE,
    contacts: Callable[[SwingChannels], ShiftEvidence] | None = None,
    min_loaded_n: float | None = None,
) -> OperatorResult:
    """Compose once on a common grid and measure only after closed-chain IK.

    The model adapter supplies the calibrated arc morph and grip projector.
    They must raise on failure and preserve coupled trunk motion. Speed closure
    and admission are later stages, never inferred from these kinematic targets.
    """
    if (contacts is None) != (min_loaded_n is None):
        raise ValueError("Provide both contact evaluation and load threshold")
    request = SwingFamilySpec.model_validate(spec.model_dump(warnings=False))
    base = baseline.checked(phases)
    axis = unit_axis(target_line)
    pelvis = apply_lateral_shift(
        phases,
        base.pelvis_m,
        lateral_shift_scale=request.lateral_shift_scale,
        target_line=axis,
    )
    path = replace(base.checked(phases), pelvis_m=pelvis)
    if request.arc_length_scale != 1:
        if calibrate_arc is None:
            raise ValueError("A non-neutral arc requires model calibration")
        path = calibrate_arc(path, request.arc_length_scale).checked(phases, base)
    grip, frames = apply_plane_tilt(
        phases,
        path.grip_m,
        path.grip_frames,
        plane_tilt_deg=request.plane_tilt_deg,
        target_line=axis,
    )
    lag = apply_wrist_lag(
        phases, path.ulnar_deviation_rad, lag_delta_deg=request.lag_delta_deg
    )
    face = apply_face_rotation(
        phases, path.forearm_rad, face_rotation_scale=request.face_rotation_scale
    )
    targets = replace(
        path,
        grip_m=grip,
        grip_frames=frames,
        ulnar_deviation_rad=lag.ulnar_deviation_rad,
        forearm_rad=face,
    )
    projected = project(targets).checked(phases, base)
    achieved = _measure(phases, base, projected, axis)
    balance = None
    if contacts is not None and min_loaded_n is not None:
        balance = evaluate_balance(
            phases,
            projected.pelvis_m,
            evaluate=lambda p: contacts(replace(projected.checked(phases), pelvis_m=p)),
            min_loaded_n=min_loaded_n,
        )
        achieved = AchievedParams.model_validate(
            achieved.model_dump() | balance.metrics.model_dump(exclude_none=True)
        )
    return OperatorResult(projected, request, achieved, balance)
