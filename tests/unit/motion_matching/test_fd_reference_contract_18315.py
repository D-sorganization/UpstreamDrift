"""Failing-first tests for the forward-dynamics reference contract (#18315)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_matching.fd_reference_contract import (
    GROUND_REACTION_UNVERIFIED_LABEL,
    OUTPUT_ONLY_QUANTITIES,
    REASON_DIFFERENTIATED_ACCELERATION,
    REASON_GRF_UNVERIFIED,
    REASON_GROUND_REACTION_OUTPUT_ONLY,
    REASON_NO_TRACKED_CHANNELS,
    REASON_TOLERANCE_TOO_TIGHT,
    REASON_UNKNOWN_CHANNEL,
    TRACKED_CHANNELS,
    FdReferenceContractError,
    ForbiddenTrackingChannelError,
    ReferenceHygieneError,
    SmoothedMotionReference,
    ToleranceBelowFitUncertaintyError,
    UnverifiedGroundReactionError,
    build_fd_reference_contract,
)

pytestmark = pytest.mark.unit

_FRAMES = 41


def _spd_cov(dim: int, seed: int) -> np.ndarray:
    a = np.random.default_rng(seed).normal(scale=2e-3, size=(_FRAMES, dim, dim))
    return np.einsum("fij,fkj->fik", a, a) + np.eye(dim)[None] * 1e-6


def _synthetic_reference() -> SmoothedMotionReference:
    """Smooth synthetic swing at 240 Hz; no real capture data."""
    phase = 2.0 * np.pi * 1.5 * np.arange(_FRAMES, dtype=np.float64) / 240.0
    freqs = np.arange(1, 5, dtype=np.float64)
    q = 0.3 * np.sin(np.outer(phase, freqs))
    qdot = 0.3 * 2.0 * np.pi * 1.5 * np.cos(np.outer(phase, freqs)) * freqs[None, :]
    com = np.column_stack(
        [0.05 * np.sin(phase), 0.02 * np.cos(phase), 1.0 + 0.01 * np.sin(phase)]
    )
    clubhead = np.column_stack(
        [0.8 * np.sin(phase), 0.9 * np.cos(phase), 0.6 + 0.3 * np.sin(phase)]
    )
    cov = {
        "spline_q": _spd_cov(4, 1),
        "spline_qdot": _spd_cov(4, 2),
        "com": _spd_cov(3, 3),
        "clubhead": _spd_cov(3, 4),
    }
    return SmoothedMotionReference(
        np.arange(_FRAMES, dtype=np.float64) / 240.0,
        q,
        qdot,
        com,
        clubhead,
        cov,
        ("GRF_PLAUSIBLE",),
    )


def _with_cov(ref: SmoothedMotionReference, name: str, cov: np.ndarray):
    return replace(ref, fit_covariance={**ref.fit_covariance, name: cov})


def _set_field(field: str, index: tuple[int, ...], value: float):
    def mutate(ref: SmoothedMotionReference) -> SmoothedMotionReference:
        arr = getattr(ref, field).copy()
        arr[index] = value
        return replace(ref, **{field: arr})

    return mutate


def _cov_as(name: str, make: Callable[[np.ndarray], np.ndarray]):
    def mutate(ref: SmoothedMotionReference) -> SmoothedMotionReference:
        return _with_cov(ref, name, make(ref.fit_covariance[name].copy()))

    return mutate


def _asymmetric(cov: np.ndarray) -> np.ndarray:
    cov[:, 0, 1] += 1e-3
    return cov


def _nan_at_frame_2(cov: np.ndarray) -> np.ndarray:
    cov[2, 1, 1] = np.nan
    return cov


_BAD_REFERENCES: list[Callable[[SmoothedMotionReference], SmoothedMotionReference]] = [
    _set_field("spline_q", (3, 1), np.nan),
    _set_field("com", (5, 2), np.inf),
    lambda r: replace(r, spline_q=r.spline_q > 0.0),
    _set_field("time_s", (10,), 9.0 / 240.0),
    lambda r: replace(r, time_s=np.array([0.0])),
    lambda r: replace(r, spline_qdot=r.spline_qdot[:, :-1]),
    lambda r: replace(r, com=r.com[:, :2]),
    lambda r: replace(r, labels="GRF_PLAUSIBLE"),  # type: ignore[arg-type]
    _cov_as("com", _asymmetric),
    _cov_as("com", _nan_at_frame_2),
    _cov_as("com", np.zeros_like),
    _cov_as("com", lambda c: -c),
    _cov_as("com", lambda c: c[:, :2, :2]),
    lambda r: replace(
        r,
        fit_covariance={k: v for k, v in r.fit_covariance.items() if k != "clubhead"},
    ),
    lambda r: _with_cov(r, "pelvis", r.fit_covariance["com"]),
]


def test_tracks_only_spline_q_qdot_com_and_clubhead_with_grf_as_output() -> None:
    ref = _synthetic_reference()
    contract = build_fd_reference_contract(ref)

    assert contract.schema_version == "fd-reference-contract/1"
    assert tuple(ch.name for ch in contract.channels) == TRACKED_CHANNELS
    assert contract.outputs == OUTPUT_ONLY_QUANTITIES == ("ground_reaction_force",)
    assert "ground_reaction_force" not in {ch.name for ch in contract.channels}
    for ch in contract.channels:
        np.testing.assert_array_equal(ch.target, getattr(ref, ch.name))
    assert contract.labels == ("GRF_PLAUSIBLE",)


def test_channel_weight_is_inverse_fit_covariance() -> None:
    ref = _synthetic_reference()
    contract = build_fd_reference_contract(ref)

    for ch in contract.channels:
        cov = ref.fit_covariance[ch.name]
        for frame in range(_FRAMES):
            np.testing.assert_allclose(ch.weight[frame], np.linalg.inv(cov[frame]))
            np.testing.assert_allclose(
                ch.weight[frame] @ cov[frame], np.eye(cov.shape[1]), atol=1e-6
            )

    com = contract.channel("com")
    residual = np.full_like(com.target, 0.01)
    weighted = np.einsum("fi,fij,fj->", residual, com.weight, residual)
    direct = sum(
        float(residual[f] @ np.linalg.inv(ref.fit_covariance["com"][f]) @ residual[f])
        for f in range(_FRAMES)
    )
    assert weighted == pytest.approx(direct, rel=1e-9)


def test_tolerance_defaults_to_fit_uncertainty_and_never_tightens_below_it() -> None:
    ref = _synthetic_reference()
    contract = build_fd_reference_contract(ref)
    sigma_com = np.sqrt(np.diagonal(ref.fit_covariance["com"], axis1=1, axis2=2))

    for ch in contract.channels:
        sigma = np.sqrt(np.diagonal(ref.fit_covariance[ch.name], axis1=1, axis2=2))
        np.testing.assert_allclose(ch.uncertainty, sigma)
        np.testing.assert_allclose(ch.tolerance, sigma)
        assert np.all(ch.tolerance >= ch.uncertainty)

    looser = build_fd_reference_contract(ref, tolerances={"com": 3.0})
    np.testing.assert_allclose(looser.channel("com").tolerance, 3.0)

    with pytest.raises(ToleranceBelowFitUncertaintyError) as exc:
        build_fd_reference_contract(ref, tolerances={"com": 0.5 * sigma_com})
    assert exc.value.reason == REASON_TOLERANCE_TOO_TIGHT

    tight_scalar = float(sigma_com.max()) * 0.99
    with pytest.raises(ToleranceBelowFitUncertaintyError):
        build_fd_reference_contract(ref, tolerances={"com": tight_scalar})

    exact = build_fd_reference_contract(ref, tolerances={"com": sigma_com})
    np.testing.assert_allclose(exact.channel("com").tolerance, sigma_com)


@pytest.mark.parametrize(
    "name", ["spline_qddot", "qdd", "com_acceleration", "clubhead_acc"]
)
def test_refuses_to_track_differentiated_accelerations(name: str) -> None:
    ref = _synthetic_reference()
    with pytest.raises(ForbiddenTrackingChannelError) as exc:
        build_fd_reference_contract(ref, requested_channels=(name,))
    assert exc.value.reason == REASON_DIFFERENTIATED_ACCELERATION
    assert name in str(exc.value)

    dim = 3 if ("com" in name or "clubhead" in name) else 4
    with pytest.raises(ForbiddenTrackingChannelError) as exc2:
        build_fd_reference_contract(_with_cov(ref, name, _spd_cov(dim, 9)))
    assert exc2.value.reason == REASON_DIFFERENTIATED_ACCELERATION


@pytest.mark.parametrize(
    "name", ["ground_reaction_force", "grf", "ground_reaction_wrench", "contact_force"]
)
def test_refuses_ground_reaction_as_a_tracking_target(name: str) -> None:
    ref = _synthetic_reference()
    with pytest.raises(ForbiddenTrackingChannelError) as exc:
        build_fd_reference_contract(ref, requested_channels=(name,))
    assert exc.value.reason == REASON_GROUND_REACTION_OUTPUT_ONLY

    with pytest.raises(ForbiddenTrackingChannelError) as exc2:
        build_fd_reference_contract(_with_cov(ref, name, _spd_cov(3, 10)))
    assert exc2.value.reason == REASON_GROUND_REACTION_OUTPUT_ONLY


def test_refuses_reference_labelled_grf_unverified() -> None:
    ref = _synthetic_reference()
    with pytest.raises(UnverifiedGroundReactionError) as exc:
        build_fd_reference_contract(
            replace(ref, labels=(GROUND_REACTION_UNVERIFIED_LABEL,))
        )
    assert exc.value.reason == REASON_GRF_UNVERIFIED
    assert "GRF_UNVERIFIED" in str(exc.value)

    with pytest.raises(UnverifiedGroundReactionError):
        build_fd_reference_contract(
            replace(ref, labels=("GRF_PLAUSIBLE", "ASSUMED_TIMEBASE", "GRF_UNVERIFIED"))
        )

    accepted = build_fd_reference_contract(
        replace(ref, labels=("GRF_PLAUSIBLE", "ASSUMED_TIMEBASE"))
    )
    assert accepted.labels == ("GRF_PLAUSIBLE", "ASSUMED_TIMEBASE")


@pytest.mark.parametrize("mutate", _BAD_REFERENCES)
def test_malformed_reference_is_rejected_fail_closed(
    mutate: Callable[[SmoothedMotionReference], SmoothedMotionReference],
) -> None:
    with pytest.raises(ReferenceHygieneError):
        build_fd_reference_contract(mutate(_synthetic_reference()))


def test_contract_is_immutable_and_receipted_deterministically() -> None:
    ref = _synthetic_reference()
    snapshot = {k: v.copy() for k, v in ref.fit_covariance.items()}
    q_before = ref.spline_q.copy()

    first = build_fd_reference_contract(ref)
    second = build_fd_reference_contract(ref)
    assert len(first.receipt_sha256) == 64
    assert first.receipt_sha256 == second.receipt_sha256

    np.testing.assert_array_equal(ref.spline_q, q_before)
    for key, value in ref.fit_covariance.items():
        np.testing.assert_array_equal(value, snapshot[key])

    com = first.channel("com")
    with pytest.raises(ValueError):
        com.tolerance[0, 0] = 1.0
    with pytest.raises(ValueError):
        com.weight[0, 0, 0] = 1.0

    payload = first.to_dict()
    assert json.loads(json.dumps(payload))["receipt_sha256"] == first.receipt_sha256
    assert payload["tracked_channels"] == list(TRACKED_CHANNELS)
    assert payload["output_only"] == ["ground_reaction_force"]

    changed = build_fd_reference_contract(_cov_as("com", lambda c: 2.0 * c)(ref))
    assert changed.receipt_sha256 != first.receipt_sha256


def test_requested_channel_subset_keeps_canonical_order_and_rejects_unknown() -> None:
    ref = _synthetic_reference()
    subset = build_fd_reference_contract(
        ref, requested_channels=("clubhead", "spline_q")
    )
    assert tuple(ch.name for ch in subset.channels) == ("spline_q", "clubhead")

    with pytest.raises(FdReferenceContractError) as exc:
        build_fd_reference_contract(ref, requested_channels=("pelvis",))
    assert exc.value.reason == REASON_UNKNOWN_CHANNEL

    with pytest.raises(FdReferenceContractError) as exc2:
        build_fd_reference_contract(ref, requested_channels=())
    assert exc2.value.reason == REASON_NO_TRACKED_CHANNELS
