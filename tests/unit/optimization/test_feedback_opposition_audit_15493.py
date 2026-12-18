"""PD-feedback-opposes-feedforward sensitivity audit (Refs #15493 Slice 3).

The panel rule: add reference shifts ``delta_q_ref`` only if a sensitivity
audit shows PD feedback opposing the feedforward residual ``delta_tau_ff``.
The recorded bundle holds ``tau_cmd``, ``tau_ff_ref``, gains and both
trajectories, so both terms follow from the control law sample by sample.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.optimization.feedback_opposition_audit import (
    DEFAULT_CANCELLATION_THRESHOLD,
    DEFAULT_MIN_RESIDUAL_RMS_NM,
    FeedbackOppositionSettings,
    audit_feedback_opposition,
)
from tests.unit.optimization.test_solution_bundle import N_JOINTS, _bundle

pytestmark = pytest.mark.unit

#: feedforward residual amplitude used by the fixtures [N m]
RESIDUAL_NM = 7.5
#: ratio of feedback to residual used to build each case
REINFORCING = 0.25
TOL = 1e-9


def _residual(time: np.ndarray) -> np.ndarray:
    """A smooth, joint-dependent residual that is nonzero on every joint."""
    phase = np.arange(1, N_JOINTS + 1)[None, :]
    return RESIDUAL_NM * np.sin(np.pi * time[:, None] / time[-1] * phase + phase)


def _with_feedback_ratio(ratio: float, residual_scale: float = 1.0):
    """Bundle whose PD feedback equals ``ratio`` times the feedforward residual.

    The rollout keeps ``qd == qd_ref`` and offsets ``q`` so that
    ``kp * (q_ref - q) == ratio * delta_tau_ff``; ``tau_cmd`` follows the
    control law exactly.
    """
    base = _bundle()
    arrays = dict(base.arrays)
    time = np.asarray(arrays["time"])
    kp = np.asarray(arrays["kp"])
    delta = residual_scale * _residual(time)
    feedback = ratio * delta
    arrays["q_rollout"] = np.asarray(arrays["q_ref"]) - feedback / kp
    arrays["qd_rollout"] = np.asarray(arrays["qd_ref"])
    arrays["tau_cmd"] = np.asarray(arrays["tau_ff_ref"]) + delta + feedback
    return replace(base, arrays=arrays), delta, feedback


def test_zero_tracking_error_means_no_cancellation() -> None:
    bundle, delta, _ = _with_feedback_ratio(0.0)
    audit = audit_feedback_opposition(bundle)

    assert audit.cancellation_ratio == pytest.approx((0.0,) * N_JOINTS, abs=TOL)
    assert audit.reference_shift_indicated is False
    rms = np.sqrt(np.mean(delta**2, axis=0))
    assert audit.residual_rms_nm == pytest.approx(tuple(rms))


def test_feedback_that_cancels_the_residual_indicates_a_reference_shift() -> None:
    bundle, _, _ = _with_feedback_ratio(-1.0)
    audit = audit_feedback_opposition(bundle)

    assert audit.cancellation_ratio == pytest.approx((1.0,) * N_JOINTS)
    assert audit.opposing_sample_fraction == pytest.approx((1.0,) * N_JOINTS)
    assert audit.reference_shift_indicated is True
    assert audit.indicating_joints == tuple(bundle.joint_order)


def test_reinforcing_feedback_has_negative_ratio_and_no_shift() -> None:
    bundle, _, _ = _with_feedback_ratio(REINFORCING)
    audit = audit_feedback_opposition(bundle)

    assert audit.cancellation_ratio == pytest.approx((-REINFORCING,) * N_JOINTS)
    assert audit.opposing_sample_fraction == pytest.approx((0.0,) * N_JOINTS)
    assert audit.reference_shift_indicated is False


def test_threshold_is_inclusive_and_comes_from_settings() -> None:
    threshold = DEFAULT_CANCELLATION_THRESHOLD
    at = audit_feedback_opposition(_with_feedback_ratio(-threshold)[0])
    assert at.reference_shift_indicated is True

    stricter = FeedbackOppositionSettings(
        cancellation_threshold=min(1.0, threshold + REINFORCING)
    )
    below = audit_feedback_opposition(_with_feedback_ratio(-threshold)[0], stricter)
    assert below.reference_shift_indicated is False


def test_ratio_is_time_weighted_by_trapezoid() -> None:
    bundle, delta, feedback = _with_feedback_ratio(-1.0)
    arrays = dict(bundle.arrays)
    time = np.asarray(arrays["time"]) ** 2  # nonuniform, still increasing
    arrays["time"] = time
    # Feedback opposes only on the first half of the samples.
    half = time.shape[0] // 2
    feedback = feedback.copy()
    feedback[half:] = 0.0
    kp = np.asarray(arrays["kp"])
    arrays["q_rollout"] = np.asarray(arrays["q_ref"]) - feedback / kp
    arrays["tau_cmd"] = np.asarray(arrays["tau_ff_ref"]) + delta + feedback
    audit = audit_feedback_opposition(replace(bundle, arrays=arrays))

    expected = -np.trapezoid(feedback * delta, time, axis=0) / np.trapezoid(
        delta**2, time, axis=0
    )
    assert audit.cancellation_ratio == pytest.approx(tuple(expected))


def test_negligible_residual_joint_is_inactive() -> None:
    bundle, _, _ = _with_feedback_ratio(-1.0, residual_scale=0.0)
    audit = audit_feedback_opposition(bundle)

    assert audit.cancellation_ratio == (None,) * N_JOINTS
    assert audit.reference_shift_indicated is False
    assert audit.indicating_joints == ()


def test_derivative_feedback_counts_too() -> None:
    """Kd times the velocity error is part of the opposing feedback."""
    base = _bundle()
    arrays = dict(base.arrays)
    time = np.asarray(arrays["time"])
    kd = np.asarray(arrays["kd"])
    delta = _residual(time)
    arrays["q_rollout"] = np.asarray(arrays["q_ref"])
    arrays["qd_rollout"] = np.asarray(arrays["qd_ref"]) + delta / kd
    arrays["tau_cmd"] = np.asarray(arrays["tau_ff_ref"])  # delta + (-delta)
    audit = audit_feedback_opposition(replace(base, arrays=arrays))

    assert audit.cancellation_ratio == pytest.approx((1.0,) * N_JOINTS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cancellation_threshold": 0.0},
        {"cancellation_threshold": 1.5},
        {"cancellation_threshold": float("nan")},
        {"cancellation_threshold": True},
        {"min_residual_rms_nm": -1.0},
        {"min_residual_rms_nm": float("inf")},
        {"min_residual_rms_nm": "1"},
    ],
)
def test_settings_reject_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        FeedbackOppositionSettings(**kwargs)  # type: ignore[arg-type]


def test_defaults_come_from_named_settings() -> None:
    settings = FeedbackOppositionSettings()
    assert settings.cancellation_threshold == DEFAULT_CANCELLATION_THRESHOLD
    assert settings.min_residual_rms_nm == DEFAULT_MIN_RESIDUAL_RMS_NM


def test_rejects_non_bundle_and_bad_settings() -> None:
    with pytest.raises(TypeError, match="SolutionBundle"):
        audit_feedback_opposition({"arrays": {}})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="FeedbackOppositionSettings"):
        audit_feedback_opposition(_bundle(), settings={})  # type: ignore[arg-type]


def test_rejects_non_finite_or_misshapen_arrays() -> None:
    bundle = _bundle()
    arrays = dict(bundle.arrays)
    arrays["tau_cmd"] = np.asarray(arrays["tau_cmd"]).copy()
    arrays["tau_cmd"][0, 0] = np.nan
    with pytest.raises(ValueError, match="tau_cmd"):
        audit_feedback_opposition(replace(bundle, arrays=arrays))

    arrays = dict(bundle.arrays)
    arrays["kp"] = np.asarray(arrays["kp"])[:-1]
    with pytest.raises(ValueError, match="kp"):
        audit_feedback_opposition(replace(bundle, arrays=arrays))


@pytest.mark.parametrize("name", ["time", "tau_cmd", "q_rollout", "kp", "kd"])
def test_missing_array_is_named_as_missing(name: str) -> None:
    """A bundle array dropped after construction fails closed, naming the array."""
    bundle = _bundle()
    del bundle.arrays[name]
    with pytest.raises(ValueError, match=rf"{name}.*missing"):
        audit_feedback_opposition(bundle)
