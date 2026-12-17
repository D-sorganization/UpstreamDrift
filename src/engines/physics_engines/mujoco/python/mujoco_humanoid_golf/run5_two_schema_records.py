"""Run 5 segment angular speeds as #16739 Schema A records (#16735).

Run 5 (#16738) measures torso/arm/club world angular velocities on the
``mu_0.8`` control swing but reports only peak *order*. This module states the
same trajectories in the Two-Schema Reporting Standard so a reader gets the
peak speeds with their frame, rate kind and time origin made explicit.

Calculation reference (SI, float64, right-handed Z-up world ``z_up_rh``):

- Input ``omega_world_radps[k, s]`` is segment ``s``'s world angular velocity
  after step ``k + 1`` of size ``dt_s``; the last step is impact, so step ``k``
  is at ``(k + 1 - n) * dt_s`` seconds relative to impact (``<= 0``).
- Per segment, two ``absolute`` records: ``norm`` peak of ``|omega|`` and
  ``signed_component`` peak of ``omega . e_axis`` for ``settings.signed_axis``.
- Per adjacent pair (proximal ``p``, distal ``d``), one ``relative`` ``norm``
  record of ``omega_d - omega_p``, labelled ``"<d>_rel_<p>"``.
- Postcondition at every step: ``|omega_d|`` lies inside
  ``absolute_norm_bounds(|omega_p|, |omega_rel|)`` widened by
  ``settings.triangle_atol_rad_s``, and every record passes ``validate_record``.

Peak values are not sequencing evidence (#16735): this module reports speeds,
not a transfer claim. Guards are ``if ...: raise``, so ``python -O`` keeps them.

Reproduce: ``python3 -O -m pytest
tests/unit/engines/mujoco/test_run5_two_schema_records_16735.py``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.biomechanics.two_schema_reporting import (
    ANGULAR_SPEED_SCHEMA_ID,
    SCHEMA_VERSION,
    absolute_norm_bounds,
    validate_record,
)
from src.shared.python.physics.verification_runs_protocol import GROUND_MODES

from .verification_runs_2_4_5 import (
    DT_S,
    SEGMENTS,
    VerificationRunError,
    simulate_swing,
)

COORDINATE_FRAME = "z_up_rh"
_AXIS_INDEX_SIGN: dict[str, tuple[int, float]] = {
    f"{sign}{name}": (index, -1.0 if sign else 1.0)
    for index, name in enumerate("xyz")
    for sign in ("", "-")
}


def _require_label(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or not value.isascii():
        raise VerificationRunError(f"{name} must be a non-empty ASCII string")


def _require_finite_non_negative(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VerificationRunError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number >= 0.0):
        raise VerificationRunError(f"{name} must be finite and >= 0, got {value!r}")
    return number


@dataclass(frozen=True)
class Run5SchemaSettings:
    """Labels and tolerances for the Run 5 Schema A records."""

    ground_mode: str = "mu_0.8"
    time_origin: str = "impact_s_0"
    filtering: str = "none_declared"
    signed_axis: str = "z"
    #: Slack on the per-step triangle bound [rad/s] (float rounding only).
    triangle_atol_rad_s: float = 1e-9

    def __post_init__(self) -> None:
        """Reject settings that could not yield a valid Schema A record."""
        if self.ground_mode not in GROUND_MODES:
            raise VerificationRunError(f"ground_mode must be one of {GROUND_MODES}")
        _require_label("time_origin", self.time_origin)
        _require_label("filtering", self.filtering)
        if self.signed_axis not in _AXIS_INDEX_SIGN:
            raise VerificationRunError(
                f"signed_axis must be one of {sorted(_AXIS_INDEX_SIGN)}"
            )
        _require_finite_non_negative("triangle_atol_rad_s", self.triangle_atol_rad_s)


DEFAULT_RUN5_SCHEMA_SETTINGS = Run5SchemaSettings()


def _omega_array(omega_world_radps: object, n_segments: int) -> np.ndarray:
    raw = np.asarray(omega_world_radps)
    if raw.dtype.kind not in "iuf":
        raise VerificationRunError(f"omega_world_radps must be real, got {raw.dtype}")
    if raw.ndim != 3 or raw.shape[1:] != (n_segments, 3) or raw.shape[0] < 2:
        raise VerificationRunError(
            f"omega_world_radps must be (steps >= 2, {n_segments}, 3), got {raw.shape}"
        )
    omega = np.array(raw, dtype=np.float64)
    if not np.isfinite(omega).all():
        raise VerificationRunError("omega_world_radps contains NaN or inf")
    return omega


def _record(
    segment: str,
    rate_kind: str,
    quantity: str,
    axis: str | None,
    signal: np.ndarray,
    dt_s: float,
    settings: Run5SchemaSettings,
) -> dict[str, Any]:
    peak = int(np.argmax(signal))
    return validate_record(
        ANGULAR_SPEED_SCHEMA_ID,
        {
            "schema_id": ANGULAR_SPEED_SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "segment": segment,
            "rate_kind": rate_kind,
            "quantity": quantity,
            "frame": COORDINATE_FRAME,
            "axis": axis,
            "peak_value_rad_s": float(signal[peak]),
            "peak_time_s": (peak + 1 - signal.shape[0]) * dt_s,
            "time_origin": settings.time_origin,
            "filtering": settings.filtering,
        },
    )


def _check_triangle(
    absolute: np.ndarray,
    proximal: np.ndarray,
    relative: np.ndarray,
    atol: float,
) -> None:
    for step, (w_abs, w_prox, w_rel) in enumerate(
        zip(absolute, proximal, relative, strict=True)
    ):
        lower, upper = absolute_norm_bounds(float(w_prox), float(w_rel))
        if not lower - atol <= float(w_abs) <= upper + atol:
            raise VerificationRunError(
                f"step {step}: |omega| {w_abs} outside triangle bounds "
                f"[{lower}, {upper}] rad/s"
            )


def run5_angular_speed_records(
    omega_world_radps: np.ndarray,
    dt_s: float,
    *,
    segments: tuple[str, ...] = SEGMENTS,
    settings: Run5SchemaSettings = DEFAULT_RUN5_SCHEMA_SETTINGS,
) -> tuple[dict[str, Any], ...]:
    """Return canonical Schema A records for a proximal-to-distal segment chain.

    Precondition: ``omega_world_radps`` is a finite real ``(steps >= 2,
    len(segments), 3)`` array, ``dt_s`` is finite and > 0, ``segments`` are
    unique non-empty ASCII labels ordered proximal to distal.
    Postcondition: ``2 * len(segments) + len(segments) - 1`` records, each
    already canonical under ``validate_record``.
    """
    if not isinstance(settings, Run5SchemaSettings):
        raise VerificationRunError("settings must be a Run5SchemaSettings")
    for name in segments:
        _require_label("segment", name)
    if not segments or len(set(segments)) != len(segments):
        raise VerificationRunError("segments must be non-empty and unique")
    if _require_finite_non_negative("dt_s", dt_s) == 0.0:
        raise VerificationRunError("dt_s must be > 0")
    omega = _omega_array(omega_world_radps, len(segments))
    index, sign = _AXIS_INDEX_SIGN[settings.signed_axis]
    norms = np.linalg.norm(omega, axis=2)
    records = []
    for k, name in enumerate(segments):
        records.append(
            _record(name, "absolute", "norm", None, norms[:, k], dt_s, settings)
        )
        signed = sign * omega[:, k, index]
        records.append(
            _record(name, "absolute", "signed_component", settings.signed_axis,
                    signed, dt_s, settings)
        )  # fmt: skip
    for k in range(1, len(segments)):
        relative = np.linalg.norm(omega[:, k] - omega[:, k - 1], axis=1)
        _check_triangle(
            norms[:, k], norms[:, k - 1], relative, settings.triangle_atol_rad_s
        )
        label = f"{segments[k]}_rel_{segments[k - 1]}"
        records.append(
            _record(label, "relative", "norm", None, relative, dt_s, settings)
        )
    return tuple(records)


def run5_control_angular_speed_records(
    dt_s: float = DT_S,
    settings: Run5SchemaSettings = DEFAULT_RUN5_SCHEMA_SETTINGS,
) -> tuple[dict[str, Any], ...]:
    """Simulate the Run 5 control swing and return its Schema A records."""
    if not isinstance(settings, Run5SchemaSettings):
        raise VerificationRunError("settings must be a Run5SchemaSettings")
    swing = simulate_swing(settings.ground_mode, dt_s)
    return run5_angular_speed_records(swing.omega_world_radps, dt_s, settings=settings)
