"""Sensitivity audit: does PD feedback oppose the feedforward residual?

Part of #15493 Slice 3. Under the Option B control law

    tau_cmd = tau_ff_ref + delta_tau_ff + Kp (q_ref - q) + Kd (qd_ref - qd)

the panel adds reference shifts ``delta_q_ref`` only when an audit shows the
PD feedback ``tau_fb`` opposing ``delta_tau_ff``. A recorded Solution Bundle
holds ``tau_cmd``, ``tau_ff_ref``, the gains and both trajectories, so both
terms follow sample by sample: ``tau_fb`` from the gains and tracking errors,
and ``delta_tau_ff = tau_cmd - tau_ff_ref - tau_fb``. ``tau_cmd`` is the
command before saturation, so saturation does not enter the decomposition.

Per joint the audit reports the time-weighted (trapezoid) cancellation ratio

    c = -int(tau_fb * delta_tau_ff) dt / int(delta_tau_ff ** 2) dt,

which is 1 when feedback cancels the residual, 0 when it is orthogonal and
negative when it reinforces it; the fraction of samples where the two have
opposite signs; and the residual RMS. A joint whose residual RMS is below
``min_residual_rms_nm`` is inactive (``None``): there is nothing to oppose.
A reference shift is indicated when any active joint has ``c`` at or above
``cancellation_threshold``. This is a sampled diagnostic of one recorded
rollout; it does not establish inter-sample behaviour or feasibility.

Checks raise explicitly, so they hold under ``python -O``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from src.shared.python.optimization._finite_array import finite_real_array
from src.shared.python.optimization.solution_bundle import SolutionBundle

__all__ = [
    "DEFAULT_CANCELLATION_THRESHOLD",
    "DEFAULT_MIN_RESIDUAL_RMS_NM",
    "FeedbackOppositionAudit",
    "FeedbackOppositionSettings",
    "audit_feedback_opposition",
]

#: feedback cancelling at least half of the residual's projection indicates a shift
DEFAULT_CANCELLATION_THRESHOLD = 0.5
#: a residual below this RMS [N m] is treated as absent on that joint
DEFAULT_MIN_RESIDUAL_RMS_NM = 1e-9
_TRAJECTORY_ARRAYS = (
    "q_ref",
    "qd_ref",
    "q_rollout",
    "qd_rollout",
    "tau_ff_ref",
    "tau_cmd",
)
_GAIN_ARRAYS = ("kp", "kd")


def _require_real(value: object, name: str) -> float:
    """Return ``value`` as a finite float; bool and non-numbers are rejected."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class FeedbackOppositionSettings:
    """Decision settings for :func:`audit_feedback_opposition`."""

    cancellation_threshold: float = DEFAULT_CANCELLATION_THRESHOLD
    min_residual_rms_nm: float = DEFAULT_MIN_RESIDUAL_RMS_NM

    def __post_init__(self) -> None:
        """Require a threshold in (0, 1] and a non-negative residual floor."""
        threshold = _require_real(self.cancellation_threshold, "cancellation_threshold")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("cancellation_threshold must lie in (0, 1]")
        floor = _require_real(self.min_residual_rms_nm, "min_residual_rms_nm")
        if floor < 0.0:
            raise ValueError("min_residual_rms_nm must be non-negative")


@dataclass(frozen=True)
class FeedbackOppositionAudit:
    """Per-joint sensitivity results in ``joint_order``; ``None`` = inactive."""

    joint_order: tuple[str, ...]
    cancellation_ratio: tuple[float | None, ...]
    opposing_sample_fraction: tuple[float | None, ...]
    residual_rms_nm: tuple[float, ...]
    feedback_rms_nm: tuple[float, ...]
    settings: FeedbackOppositionSettings

    @property
    def indicating_joints(self) -> tuple[str, ...]:
        """Active joints whose cancellation ratio meets the threshold."""
        threshold = self.settings.cancellation_threshold
        return tuple(
            joint
            for joint, ratio in zip(
                self.joint_order, self.cancellation_ratio, strict=True
            )
            if ratio is not None and ratio >= threshold
        )

    @property
    def reference_shift_indicated(self) -> bool:
        """Whether the panel rule admits reference shifts ``delta_q_ref``."""
        return bool(self.indicating_joints)


def _recorded_array(bundle: SolutionBundle, name: str) -> NDArray[np.float64]:
    """Return the finite recorded array ``name``; a missing one raises ``ValueError``."""
    if name not in bundle.arrays:
        raise ValueError(f"{name} is missing from the bundle arrays")
    return finite_real_array(bundle.arrays[name], name)


def _bundle_arrays(bundle: SolutionBundle) -> dict[str, NDArray[np.float64]]:
    """Return the finite trajectory, gain and time arrays with checked shapes."""
    joints = len(bundle.joint_order)
    time = _recorded_array(bundle, "time")
    if time.ndim != 1 or time.size < 2 or not np.all(np.diff(time) > 0.0):
        raise ValueError("time must be strictly increasing with at least two samples")
    out = {"time": time}
    for name in _TRAJECTORY_ARRAYS:
        out[name] = _recorded_array(bundle, name)
        if out[name].shape != (time.size, joints):
            raise ValueError(f"{name} must have shape {(time.size, joints)}")
    for name in _GAIN_ARRAYS:
        out[name] = _recorded_array(bundle, name)
        if out[name].shape != (joints,):
            raise ValueError(f"{name} must have shape {(joints,)}")
    return out


def audit_feedback_opposition(
    bundle: SolutionBundle, settings: FeedbackOppositionSettings | None = None
) -> FeedbackOppositionAudit:
    """Decompose ``tau_cmd`` and measure how much PD feedback opposes the residual.

    Raises:
        TypeError: ``bundle`` or ``settings`` has the wrong type.
        ValueError: a required array is missing, non-finite or misshapen, or
            the time base is not strictly increasing.

    Postcondition: ``tau_ff_ref + residual + feedback == tau_cmd`` sample-wise.
    """
    if not isinstance(bundle, SolutionBundle):
        raise TypeError("audit_feedback_opposition needs a SolutionBundle")
    cfg = FeedbackOppositionSettings() if settings is None else settings
    if not isinstance(cfg, FeedbackOppositionSettings):
        raise TypeError("settings must be FeedbackOppositionSettings")
    a = _bundle_arrays(bundle)
    feedback = a["kp"] * (a["q_ref"] - a["q_rollout"]) + a["kd"] * (
        a["qd_ref"] - a["qd_rollout"]
    )
    residual = a["tau_cmd"] - a["tau_ff_ref"] - feedback
    residual_rms = np.sqrt(np.mean(residual**2, axis=0))
    energy = np.atleast_1d(np.trapezoid(residual**2, a["time"], axis=0))
    projection = np.atleast_1d(np.trapezoid(feedback * residual, a["time"], axis=0))
    opposing = np.mean(feedback * residual < 0.0, axis=0)
    active = residual_rms >= cfg.min_residual_rms_nm
    active &= energy > 0.0
    return FeedbackOppositionAudit(
        joint_order=tuple(bundle.joint_order),
        cancellation_ratio=tuple(
            float(-p / e) if on else None
            for p, e, on in zip(projection, energy, active, strict=True)
        ),
        opposing_sample_fraction=tuple(
            float(f) if on else None for f, on in zip(opposing, active, strict=True)
        ),
        residual_rms_nm=tuple(float(v) for v in residual_rms),
        feedback_rms_nm=tuple(float(v) for v in np.sqrt(np.mean(feedback**2, axis=0))),
        settings=cfg,
    )
