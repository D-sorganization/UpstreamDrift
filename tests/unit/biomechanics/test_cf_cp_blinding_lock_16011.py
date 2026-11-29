"""Tests for the #16028 review blockers: real blinding, a lock-gated unblind,
a JSON-safe curvature contract, and a landmark that selects the hub track.

At head 3b3ccd56677a921053a05fca6f1e969bd2358b5f the plaintext coach label rode
on the analyst-facing object, the digest was unsalted over a two-value space,
``unblind()`` accepted a caller-typed boolean, ``radius_of_curvature_m`` emitted
``inf``, and ``hub_landmark`` was read by no computation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pytest

from src.shared.python.biomechanics.cf_cp_cohort import (
    COACH_REGIMES,
    AnatomicalHubLandmark,
    BlindedCoachTag,
    CohortLock,
    GolferCovariates,
    RADIUS_CEILING_M,
    RevealedCoachTag,
    SwingTrialRecord,
    build_analytic_circular_cf_fixture,
    compute_release_observables,
    hub_position_m,
    radius_is_capped,
)

pytestmark = pytest.mark.unit
SALT = "registrar-held-secret-16011"


def _cov(offset: float = 0.0) -> GolferCovariates:
    """Return a valid GolferCovariates for record construction."""
    return GolferCovariates(4.2 + offset, 46.0 + offset, 1.80, "scratch", "driver")


def _record(
    landmark: AnatomicalHubLandmark,
    hub: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> SwingTrialRecord:
    """Build a record for the given landmark over explicit wrist tracks."""
    fx = build_analytic_circular_cf_fixture(n_samples=31)
    tag = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    return SwingTrialRecord(
        "t1",
        "g1",
        landmark,
        _cov(),
        tag,
        fx.times_s,
        hub,
        fx.head_pos_m,
        left,
        right,
    )


def test_seal_requires_a_registrar_held_salt() -> None:
    """The salt has no default, and a short one is refused outright."""
    with pytest.raises(TypeError):
        BlindedCoachTag.seal("t1", "CF")
    for short in ("", "panel-16010", "x" * 15):
        with pytest.raises(ValueError, match="salt"):
            BlindedCoachTag.seal("t1", "CF", salt=short)


def test_sealed_tag_carries_no_plaintext_anywhere() -> None:
    """No attribute, field or repr of the analyst object can yield the label."""
    tag = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    names = {f.name for f in dataclasses.fields(tag)}
    assert names == {"trial_id", "digest_label"}, names
    assert not hasattr(tag, "label")
    assert not hasattr(tag, "_sealed_label")
    assert "CF" not in repr(tag) and "CP" not in repr(tag)
    for value in dataclasses.asdict(tag).values():
        assert value not in COACH_REGIMES


def test_digest_is_not_enumerable_over_the_two_value_label_space() -> None:
    """Without the secret, hashing both regimes cannot recover the label."""
    tag = BlindedCoachTag.seal("t1", "CP", salt=SALT)
    for candidate in COACH_REGIMES:
        for guess in ("", "panel-16010", "secret", SALT[:8]):
            forged = hashlib.sha256(f"{guess}:t1:{candidate}".encode()).hexdigest()
            assert forged != tag.digest_label
    assert tag.digest_label == hashlib.sha256(f"{SALT}:t1:CP".encode()).hexdigest()


def test_unblind_refuses_a_boolean_and_requires_an_attesting_lock() -> None:
    """The gate is a lock artifact, not a flag the analyst can type."""
    tag = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    with pytest.raises(TypeError):
        tag.unblind(lock_verified=True)  # type: ignore[call-arg]
    lock = CohortLock.from_tags([tag])
    with pytest.raises(TypeError):
        tag.unblind(salt=SALT)  # type: ignore[call-arg]
    other = BlindedCoachTag.seal("t9", "CP", salt=SALT)
    with pytest.raises(RuntimeError, match="not attested"):
        other.unblind(salt=SALT, lock=lock)


def test_unblind_reveals_only_under_the_matching_salt_and_lock() -> None:
    """A correct lock plus a wrong salt yields nothing, not a guessed label."""
    tag = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    lock = CohortLock.from_tags([tag])
    revealed = tag.unblind(salt=SALT, lock=lock)
    assert isinstance(revealed, RevealedCoachTag) and revealed.label == "CF"
    with pytest.raises(RuntimeError, match="salt"):
        tag.unblind(salt="x" * 16, lock=lock)


def test_lock_attests_the_exact_sealed_manifest() -> None:
    """A lock over one manifest cannot authorise a re-sealed cohort."""
    tag_cf = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    tag_cp = BlindedCoachTag.seal("t1", "CP", salt=SALT)
    lock = CohortLock.from_tags([tag_cf])
    assert lock.attests(tag_cf) and not lock.attests(tag_cp)
    with pytest.raises(RuntimeError, match="not attested"):
        tag_cp.unblind(salt=SALT, lock=lock)
    with pytest.raises(ValueError, match="manifest_digest"):
        CohortLock("not-a-digest", lock.entries)
    with pytest.raises(ValueError, match="must be unique"):
        CohortLock(lock.manifest_digest, (lock.entries[0], lock.entries[0]))
    with pytest.raises(ValueError, match="64-hex"):
        CohortLock(lock.manifest_digest, ("t1:deadbeef",))
    assert tag_cf.unblind(salt=SALT, lock=lock).label == "CF"


def test_stationary_hub_radius_is_finite_and_json_safe() -> None:
    """A dwell yields the capped radius, never inf, and serializes cleanly."""
    t = np.linspace(0.0, 1.0, 81)
    ramp = np.clip((t - 0.2) / 0.3, 0.0, 1.0)
    hub = np.column_stack([ramp, np.zeros_like(t), np.zeros_like(t)])
    head = hub + np.column_stack([np.ones_like(t), np.zeros_like(t), np.zeros_like(t)])
    obs = compute_release_observables(t, hub, head)
    assert np.isfinite(obs.radius_of_curvature_m).all()
    capped = radius_is_capped(obs.kappa_h_inv_m)
    assert capped.any(), "a straight dwell must produce capped samples"
    assert np.array_equal(
        obs.radius_of_curvature_m[capped], RADIUS_CEILING_M * np.ones(int(capped.sum()))
    )
    payload = {
        "radius_of_curvature_m": obs.radius_of_curvature_m.tolist(),
        "radius_is_capped": capped.tolist(),
    }
    assert json.dumps(payload, allow_nan=False)


def test_landmark_selects_the_hub_track() -> None:
    """The recorded landmark decides which grip track becomes the hub."""
    left = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    right = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0]])
    assert hub_position_m("left_wrist_joint_center", left, right) == pytest.approx(left)
    assert hub_position_m("right_wrist_joint_center", left, right) == pytest.approx(
        right
    )
    assert hub_position_m("mid_hands_center", left, right) == pytest.approx(
        0.5 * (left + right)
    )
    with pytest.raises(ValueError, match="Unknown anatomical hub landmark"):
        hub_position_m("elbow_center", left, right)
    with pytest.raises(ValueError, match="matching"):
        hub_position_m("mid_hands_center", left, right[:1])


def test_record_refuses_a_hub_that_contradicts_its_landmark() -> None:
    """Swapping the landmark without swapping hub_pos_m fails closed."""
    fx = build_analytic_circular_cf_fixture(n_samples=31)
    left = fx.hub_pos_m
    right = fx.hub_pos_m + np.array([0.0, 0.04, 0.0])
    lead = _record(AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER, left, left, right)
    assert lead.hub_landmark is AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER
    with pytest.raises(ValueError, match="does not match"):
        _record(AnatomicalHubLandmark.RIGHT_WRIST_JOINT_CENTER, left, left, right)
    with pytest.raises(ValueError, match="does not match"):
        _record(AnatomicalHubLandmark.MID_HANDS_CENTER, left, left, right)
    mid = 0.5 * (left + right)
    centre = _record(AnatomicalHubLandmark.MID_HANDS_CENTER, mid, left, right)
    assert centre.hub_pos_m == pytest.approx(mid)
    with pytest.raises(ValueError, match="as a pair"):
        _record(AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER, left, left, None)
