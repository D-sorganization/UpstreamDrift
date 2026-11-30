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
    HUB_SPEED_FLOOR_MPS,
    KAPPA_FLOOR_PER_M,
    RADIUS_CEILING_M,
    SHAFT_MIN_LENGTH_M,
    AnatomicalHubLandmark,
    BlindedCoachTag,
    CohortLock,
    GolferCovariates,
    ReleaseObservables,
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
    lock = CohortLock.from_tags([tag], salt=SALT)
    with pytest.raises(TypeError):
        tag.unblind(salt=SALT)  # type: ignore[call-arg]
    other = BlindedCoachTag.seal("t9", "CP", salt=SALT)
    with pytest.raises(RuntimeError, match="not attested"):
        other.unblind(salt=SALT, lock=lock)


def test_unblind_reveals_only_under_the_matching_salt_and_lock() -> None:
    """A correct lock plus a wrong salt yields nothing, not a guessed label."""
    tag = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    lock = CohortLock.from_tags([tag], salt=SALT)
    revealed = tag.unblind(salt=SALT, lock=lock)
    assert isinstance(revealed, RevealedCoachTag) and revealed.label == "CF"
    with pytest.raises(RuntimeError, match="salt"):
        tag.unblind(salt="x" * 16, lock=lock)


def test_lock_attests_the_exact_sealed_manifest() -> None:
    """A lock over one manifest cannot authorise a re-sealed cohort."""
    tag_cf = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    tag_cp = BlindedCoachTag.seal("t1", "CP", salt=SALT)
    lock = CohortLock.from_tags([tag_cf], salt=SALT)
    assert lock.attests(tag_cf) and not lock.attests(tag_cp)
    with pytest.raises(RuntimeError, match="not attested"):
        tag_cp.unblind(salt=SALT, lock=lock)
    with pytest.raises(ValueError, match="manifest_digest"):
        CohortLock("not-a-digest", lock.entries, lock.attestation)
    with pytest.raises(ValueError, match="must be unique"):
        CohortLock(
            lock.manifest_digest, (lock.entries[0], lock.entries[0]), lock.attestation
        )
    with pytest.raises(ValueError, match="64-hex"):
        CohortLock(lock.manifest_digest, ("t1:deadbeef",), lock.attestation)
    assert tag_cf.unblind(salt=SALT, lock=lock).label == "CF"


def test_lock_digest_is_recomputed_over_the_entries_it_ships() -> None:
    """The manifest digest is a check, not a caller-supplied label.

    At head 4bcd8cfa39 ``__post_init__`` only looked at the digest's length and
    alphabet, so ``CohortLock("0" * 64, rows)`` was accepted and attested, which
    made the field decorative: nothing bound it to the rows it shipped with.
    """
    tag = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    extra = BlindedCoachTag.seal("t2", "CP", salt=SALT)
    lock = CohortLock.from_tags([tag], salt=SALT)
    with pytest.raises(ValueError, match="does not cover"):
        CohortLock("0" * 64, lock.entries, lock.attestation)
    with pytest.raises(ValueError, match="does not cover"):
        CohortLock(
            lock.manifest_digest,
            lock.entries + (f"t2:{extra.digest_label}",),
            lock.attestation,
        )


def test_lock_cannot_be_minted_without_the_registrar_salt() -> None:
    """Sealing a cohort is not the same act as holding its digests.

    At head 4bcd8cfa39 ``CohortLock.from_tags`` needed no secret, so the analyst
    who already had the sealed tags could mint the very artifact that gates
    ``unblind``; the WP-3 post-lock guarantee inherits that hole. The lock is now
    keyed by the registrar, and reproducing the manifest (rows plus their SHA-256,
    both public to the analyst) is not enough to pass the gate.
    """
    tag = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    with pytest.raises(TypeError):
        CohortLock.from_tags([tag])  # type: ignore[call-arg]
    for short in ("", "panel-16010", "x" * 15):
        with pytest.raises(ValueError, match="salt"):
            CohortLock.from_tags([tag], salt=short)
    rows = (f"t1:{tag.digest_label}",)
    digest = hashlib.sha256("\n".join(rows).encode()).hexdigest()
    analyst_lock = CohortLock(digest, rows, hashlib.sha256(b"analyst-side").hexdigest())
    assert analyst_lock.attests(tag)
    with pytest.raises(RuntimeError, match="not issued under"):
        tag.unblind(salt=SALT, lock=analyst_lock)
    assert (
        CohortLock.from_tags([tag], salt=SALT).attestation != analyst_lock.attestation
    )


def test_record_requires_both_wrist_tracks_to_certify_a_landmark() -> None:
    """An unverifiable hub is a caller error, not a silently skipped check.

    At head 4bcd8cfa39 ``__post_init__`` ran the landmark cross-check only when
    both wrist tracks were present, and both defaulted to ``None``, so a record
    declaring ``MID_HANDS_CENTER`` while storing the lead-wrist track constructed
    without error -- the exact swap the CF/CP contrast turns on.
    """
    fx = build_analytic_circular_cf_fixture(n_samples=31)
    tag = BlindedCoachTag.seal("t1", "CF", salt=SALT)
    right = fx.hub_pos_m + np.array([0.0, 0.04, 0.0])
    for hidden in ((None, right), (fx.hub_pos_m, None), (None, None)):
        with pytest.raises(ValueError, match="wrist tracks"):
            SwingTrialRecord(
                "t1",
                "g1",
                AnatomicalHubLandmark.MID_HANDS_CENTER,
                _cov(),
                tag,
                fx.times_s,
                fx.hub_pos_m,
                fx.head_pos_m,
                hidden[0],
                hidden[1],
            )


def test_stationary_hub_radius_is_finite_and_json_safe() -> None:
    """A dwell yields the capped radius, never inf, and ships the cap flag.

    The third assertion used to compare ``_safe_radius`` output against
    ``radius_is_capped`` indices -- both derived from the same ``kappa <= eps``
    predicate, so it proved two functions agree with each other rather than
    either being right. It now checks the radii against the geometry: a straight
    dwell has identically zero curvature, so no sample carries a measurement.
    """
    t = np.linspace(0.0, 1.0, 81)
    ramp = np.clip((t - 0.2) / 0.3, 0.0, 1.0)
    hub = np.column_stack([ramp, np.zeros_like(t), np.zeros_like(t)])
    head = hub + np.column_stack([np.ones_like(t), np.zeros_like(t), np.zeros_like(t)])
    obs = compute_release_observables(t, hub, head)
    assert np.isfinite(obs.radius_of_curvature_m).all()
    assert np.array_equal(obs.kappa_h_inv_m, np.zeros(t.size))
    assert obs.radius_is_capped.all()
    assert np.array_equal(obs.radius_of_curvature_m, RADIUS_CEILING_M * np.ones(t.size))
    payload = {
        f.name: np.asarray(getattr(obs, f.name)).tolist()
        for f in dataclasses.fields(obs)
    }
    assert payload["radius_is_capped"].count(True) == t.size
    assert json.dumps(payload, allow_nan=False)


def test_curved_hub_publishes_measured_radii_and_no_ceiling() -> None:
    """The cap flag is not a constant: a real arc reports its own radius."""
    fx = build_analytic_circular_cf_fixture(radius_m=0.5)
    obs = compute_release_observables(fx.times_s, fx.hub_pos_m, fx.head_pos_m)
    sl = slice(3, -3)
    assert not obs.radius_is_capped[sl].any()
    np.testing.assert_allclose(obs.radius_of_curvature_m[sl], 0.5, rtol=5e-3)
    assert np.array_equal(obs.radius_is_capped, radius_is_capped(obs.kappa_h_inv_m))


def test_ceiling_radii_cannot_be_republished_as_measurements() -> None:
    """The cap flag is bound to the radii in both directions.

    Marking only "capped implies ceiling" would still let a consumer clear the
    flag and ship 1e8 m as a measured radius -- the exact silence diagnostic R4
    describes -- so the invariant is an equality and a mutation check pins it.
    """
    t = np.linspace(0.0, 1.0, 11)
    hub = np.column_stack((t, 0.1 * t, np.zeros_like(t)))
    head = hub + np.array([1.0, 0.0, 0.0])
    obs = compute_release_observables(t, hub, head)
    assert obs.radius_is_capped.all()
    with pytest.raises(ValueError, match="radius_is_capped must mark"):
        dataclasses.replace(obs, radius_is_capped=np.zeros(t.size, dtype=bool))
    with pytest.raises(ValueError, match="radius_is_capped must mark"):
        ReleaseObservables(
            obs.times_s,
            obs.kappa_h_inv_m,
            obs.psi_hub_rad,
            obs.shaft_rotation_rate_rad_s,
            obs.hub_rotation_rate_rad_s,
            0.5 * np.ones(t.size),
            np.ones(t.size, dtype=bool),
        )


def test_radius_ceiling_and_shaft_guard_keep_their_own_dimensions() -> None:
    """One epsilon cannot answer for m/s, 1/m and m at the same time.

    ``HUB_SPEED_FLOOR_MPS`` was reused as the curvature floor and as the
    degenerate-shaft threshold, which made ``RADIUS_CEILING_M`` evaluate to
    ``1 / 1e-8 m/s`` -- a divide-by-zero guard wearing the name of a physical
    ceiling. Each budget now has its own unit-carrying constant, and the public
    ``epsilon`` argument means only what its name says.
    """
    assert pytest.approx(1.0 / KAPPA_FLOOR_PER_M) == RADIUS_CEILING_M
    assert pytest.approx(1e-8) == HUB_SPEED_FLOOR_MPS
    assert pytest.approx(1e-8) == SHAFT_MIN_LENGTH_M
    t = np.linspace(0.0, 0.4, 41)
    hub = np.column_stack((t, 0.05 * np.sin(9.0 * t), np.zeros_like(t)))
    head = hub + np.array([1e-7, 0.0, 0.0])
    raised = compute_release_observables(t, hub, head, epsilon=1e-3)
    assert raised.radius_of_curvature_m.shape == t.shape
    assert raised.radius_is_capped.shape == t.shape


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
    assert np.array_equal(
        centre.hub_pos_m, hub_position_m(centre.hub_landmark, left, right)
    )
    with pytest.raises(ValueError, match="does not match"):
        _record(AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER, mid, left, right)
    with pytest.raises(ValueError, match="does not match"):
        _record(
            AnatomicalHubLandmark.RIGHT_WRIST_JOINT_CENTER, right + 1e-3, left, right
        )
    with pytest.raises(ValueError, match="wrist tracks"):
        _record(AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER, left, left, None)
