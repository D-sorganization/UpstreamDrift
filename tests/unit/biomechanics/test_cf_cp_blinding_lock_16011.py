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
    _safe_radius,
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


def test_tightening_the_curvature_floor_cannot_publish_past_the_ceiling() -> None:
    """A tighter floor may reclassify a sample, it may not lift the ceiling.

    ``require_within_registered_budget`` refuses a looser floor and always
    accepts a tighter one, and tightening used to be a licence: with
    ``floor_per_m=1e-9`` a hub curvature of 5e-9 1/m published 2e8 m -- twice the
    registered ceiling -- while ``radius_is_capped`` read False. Measured
    2026-11-30 at head 6604881f. The ceiling is the reciprocal of the *recorded*
    curvature floor, so it bounds every admitted floor.
    """
    kappa = np.array([5e-9, 5e-9, 5e-9])
    tightened = 1e-9
    assert tightened < KAPPA_FLOOR_PER_M
    radii = _safe_radius(kappa, floor_per_m=tightened)
    capped = radius_is_capped(kappa, floor_per_m=tightened)
    assert np.array_equal(radii, np.full(kappa.size, RADIUS_CEILING_M))
    assert capped.all()


@pytest.mark.parametrize("floor_per_m", [KAPPA_FLOOR_PER_M, 1e-9, 1e-12, 1e-15])
def test_no_admitted_floor_publishes_a_radius_above_the_ceiling(
    floor_per_m: float,
) -> None:
    """The ceiling bounds the reciprocal for every floor the budget admits.

    Checked against the ceiling itself rather than against the module's own
    flag: the two helpers used to agree with each other while still shipping
    2e8 m, which is why an agreement test alone did not catch it.
    """
    kappa = np.concatenate(
        (
            np.zeros(1),
            np.geomspace(1e-15, 1e3, 400),
            [floor_per_m, np.nextafter(floor_per_m, 0.0)],
        )
    )
    radii = _safe_radius(kappa, floor_per_m=floor_per_m)
    assert np.isfinite(radii).all()
    assert float(radii.max()) <= RADIUS_CEILING_M
    np.testing.assert_array_equal(
        radius_is_capped(kappa, floor_per_m=floor_per_m), radii == RADIUS_CEILING_M
    )


def test_over_ceiling_radius_cannot_be_shipped_with_the_flag_cleared() -> None:
    """No row may sit above the ceiling, flagged or not.

    The flag binding above compares the flag against *exact equality* with the
    ceiling, which leaves a producer that takes 1/kappa itself free to publish
    2e8 m with the flag cleared: ``False == (2e8 == 1e8)`` is consistent, so the
    bundle constructs and the payload reads like a measurement.
    """
    t = np.linspace(0.0, 1.0, 11)
    hub = np.column_stack((t, 0.1 * t, np.zeros_like(t)))
    head = hub + np.array([1.0, 0.0, 0.0])
    obs = compute_release_observables(t, hub, head)
    over = np.full(t.size, 2.0 * RADIUS_CEILING_M)
    with pytest.raises(ValueError, match="at or below the registered ceiling"):
        dataclasses.replace(
            obs,
            radius_of_curvature_m=over,
            radius_is_capped=np.zeros(t.size, dtype=bool),
        )


def test_radius_ceiling_and_shaft_guard_keep_their_own_dimensions() -> None:
    """One epsilon cannot answer for m/s, 1/m and m at the same time.

    ``HUB_SPEED_FLOOR_MPS`` was reused as the curvature floor and as the
    degenerate-shaft threshold, which made ``RADIUS_CEILING_M`` evaluate to
    ``1 / 1e-8 m/s`` -- a divide-by-zero guard wearing the name of a physical
    ceiling. Each budget now has its own unit-carrying constant, and the public
    ``epsilon`` argument means only what its name says: tightening it within the
    recorded budget stays legal, widening it past 1e-8 is refused (see
    test_epsilon_cannot_be_widened_past_the_recorded_speed_floor).
    """
    assert pytest.approx(1.0 / KAPPA_FLOOR_PER_M) == RADIUS_CEILING_M
    assert pytest.approx(1e-8) == HUB_SPEED_FLOOR_MPS
    assert pytest.approx(1e-8) == SHAFT_MIN_LENGTH_M
    t = np.linspace(0.0, 0.4, 41)
    hub = np.column_stack((t, 0.05 * np.sin(9.0 * t), np.zeros_like(t)))
    head = hub + np.array([1e-7, 0.0, 0.0])
    raised = compute_release_observables(t, hub, head, epsilon=1e-9)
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


def test_record_freezes_the_wrist_tracks_the_hub_is_certified_against() -> None:
    """The tracks that certify ``hub_pos_m`` cannot change after construction.

    ``__post_init__`` coerces ``times_s``/``hub_pos_m``/``head_pos_m`` to read-only
    float64 copies but stored the wrist arguments untouched, so a caller still holding
    the array it passed in could rewrite the lead track afterwards and leave a frozen
    record attesting a landmark relation that no longer holds -- silently un-doing the
    cross-check diagnostic R1 added. The tracks are the evidence, so they get the same
    treatment as the geometry they certify.
    """
    fx = build_analytic_circular_cf_fixture(n_samples=31)
    left = np.asarray(fx.hub_pos_m, dtype=float).copy()
    right = left + np.array([0.0, 0.04, 0.0])
    rec = _record(AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER, left, left, right)
    assert rec.left_wrist_m.flags.writeable is False
    assert rec.right_wrist_m.flags.writeable is False
    left[:] = 0.0
    right *= 7.0
    assert np.array_equal(
        rec.hub_pos_m,
        hub_position_m(rec.hub_landmark, rec.left_wrist_m, rec.right_wrist_m),
    )


def test_record_coerces_volunteered_wrist_tracks_to_arrays() -> None:
    """A ``FloatArray`` field may not hold a list.

    The wrist tracks are annotated ``FloatArray`` and consumed by WP-2 as arrays, but
    a volunteered list survived ``__post_init__`` unconverted, so the first
    ``record.left_wrist_m[:, 0]`` raised ``TypeError`` on a record that had passed every
    validation.
    """
    fx = build_analytic_circular_cf_fixture(n_samples=31)
    left = np.asarray(fx.hub_pos_m, dtype=float)
    right = left + np.array([0.0, 0.04, 0.0])
    rec = _record(
        AnatomicalHubLandmark.MID_HANDS_CENTER,
        0.5 * (left + right),
        left.tolist(),
        right.tolist(),
    )
    assert isinstance(rec.left_wrist_m, np.ndarray)
    assert isinstance(rec.right_wrist_m, np.ndarray)
    assert rec.left_wrist_m[:, 0].shape == (31,)
    with pytest.raises(ValueError, match="left_wrist_m must be a finite 2D array"):
        _record(
            AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER, left, [left, left], right
        )
    with pytest.raises(ValueError, match="matching"):
        _record(AnatomicalHubLandmark.MID_HANDS_CENTER, left, left, right[:5])


def test_seal_refuses_a_label_outside_the_registered_regime_alphabet() -> None:
    """Every sealed tag must be recoverable, or the lock gates a dead trial.

    ``COACH_REGIMES`` is documented as "The complete coach regime alphabet. Sealing
    outside it is a caller error", and ``unblind`` probes only those two values, yet
    ``seal`` accepted any non-empty string. A tag sealed as ``"cf"`` therefore passed
    ``CohortLock.from_tags`` and then refused to unblind under the registrar's own salt
    with a lock that attests it: the seal/attest/unblind round trip that WP-3 inherits
    was not total, and the failure surfaced only at release time.
    """
    for bogus in ("cf", "cp", "SP", "CF/CP", "None"):
        with pytest.raises(ValueError, match="coach regime"):
            BlindedCoachTag.seal("t1", bogus, salt=SALT)
    for regime in COACH_REGIMES:
        tag = BlindedCoachTag.seal("t1", regime, salt=SALT)
        lock = CohortLock.from_tags([tag], salt=SALT)
        assert tag.unblind(salt=SALT, lock=lock).label == regime


def test_radius_channel_must_be_reciprocal_of_the_shipped_curvature() -> None:
    """An uncapped row publishes the radius of the curvature it ships beside it.

    The ceiling repair (F4) bound the capped direction and the over-ceiling
    direction, but nothing bound the radius channel to ``kappa_h_inv_m`` at all:
    measured 2026-11-30 at head 7e419a03cb, a bundle with kappa = 5.0 1/m
    (radius 0.2 m) and radii = 5e7 m, flag cleared, constructed cleanly -- both
    checks passed because ``False == (5e7 == 1e8)`` is consistent. A consumer
    reading the radius channel then gets a number sixteen orders of magnitude
    away from the curvature in the same payload, which is the same silence
    diagnostic R4 described, just under the ceiling instead of over it.
    """
    n = 5
    t = np.linspace(0.0, 1.0, n)
    zero = np.zeros(n)
    kappa = np.full(n, 5.0)
    with pytest.raises(ValueError, match="reciprocal of the curvature"):
        ReleaseObservables(
            t,
            kappa,
            zero,
            zero,
            zero,
            np.full(n, 5.0e7),
            np.zeros(n, dtype=bool),
        )
    with pytest.raises(ValueError, match="reciprocal of the curvature"):
        ReleaseObservables(
            t,
            kappa,
            zero,
            zero,
            zero,
            np.full(n, 0.2 * (1.0 + 1e-3)),
            np.zeros(n, dtype=bool),
        )
    with pytest.raises(ValueError, match="ceiling predicate"):
        ReleaseObservables(
            t,
            kappa,
            zero,
            zero,
            zero,
            np.full(n, RADIUS_CEILING_M),
            np.ones(n, dtype=bool),
        )
    # A sub-floor curvature published as a measurement under a sub-ceiling radius
    # is unique to the re-derived flag: the radii are under the ceiling, the
    # flag agrees with "no row sits at the ceiling", and the measured set is
    # empty so the reciprocal allclose passes vacuously.
    with pytest.raises(ValueError, match="ceiling predicate"):
        ReleaseObservables(
            t,
            np.full(n, 5e-9),
            zero,
            zero,
            zero,
            np.full(n, 5.0e7),
            np.zeros(n, dtype=bool),
        )


def test_honest_reciprocal_channels_survive_the_binding() -> None:
    """The reciprocal binding refuses fabrications, not float round trips.

    ``1/(1/r)`` is exact for some radii and one ulp off for others (measured
    2026-11-30: 56,166 of a 400k log-uniform sweep, drift <= 2.22e-16 relative;
    the CF fixture's own default ``radius_m=0.45`` is one of them). A bit-exact
    reciprocal check would therefore reject the module's honest analytic
    fixtures, so the bound is the recorded round-time rtol, and the fixtures
    plus a reciprocal-exact sweep must keep constructing under it.
    """
    for radius_m in (0.45, 0.5, 0.28, 1.05):
        fx = build_analytic_circular_cf_fixture(radius_m=radius_m, n_samples=31)
        assert np.all(fx.expected.radius_of_curvature_m == radius_m)
    kappa = np.concatenate(
        (
            np.geomspace(np.nextafter(KAPPA_FLOOR_PER_M, np.inf), 1e3, 300),
            [np.nextafter(KAPPA_FLOOR_PER_M, np.inf)],
        )
    )
    n = kappa.size
    t = np.linspace(0.0, 1.0, n)
    zero = np.zeros(n)
    obs = ReleaseObservables(
        t,
        kappa,
        zero,
        zero,
        zero,
        _safe_radius(kappa),
        radius_is_capped(kappa),
    )
    assert not obs.radius_is_capped.any()
    np.testing.assert_array_equal(obs.radius_of_curvature_m, 1.0 / kappa)


def test_release_observables_store_read_only_copies_of_their_channels() -> None:
    """A frozen bundle may not keep pointing at the caller's evidence.

    ``SwingTrialRecord`` freezes its tracks because "an attestation is worthless
    if the caller can edit the evidence behind it after construction" (W1), yet
    the released artifact itself -- ``ReleaseObservables`` -- stored whatever the
    caller handed it. Measured 2026-11-30 at head 7e419a03cb: built from lists,
    mutating ``times[0]`` afterwards rewrote the bundle in place, and built from
    arrays the stored channels stayed writable, so a payload that had passed the
    full curvature/radius validation could be edited into an invalid one after
    the fact while the dataclass still reported frozen.
    """
    n = 11
    times = list(np.linspace(0.0, 1.0, n))
    kappa = list(np.full(n, 5.0))
    radii = [0.2] * n
    zero = [0.0] * n
    obs = ReleaseObservables(times, kappa, zero, zero, zero, radii, [False] * n)
    for name in (
        "times_s",
        "kappa_h_inv_m",
        "psi_hub_rad",
        "shaft_rotation_rate_rad_s",
        "hub_rotation_rate_rad_s",
        "radius_of_curvature_m",
        "radius_is_capped",
    ):
        chan = getattr(obs, name)
        assert isinstance(chan, np.ndarray), name
        assert chan.flags.writeable is False, name
    assert obs.psi_hub_rad is not obs.shaft_rotation_rate_rad_s
    times[0] = 999.0
    kappa[0] = 1e-9
    radii[0] = 7.0
    assert obs.times_s[0] == 0.0
    assert obs.kappa_h_inv_m[0] == 5.0
    assert obs.radius_of_curvature_m[0] == 0.2


def test_negative_curvature_is_refused_as_a_domain_error_not_a_capped_sample() -> None:
    """A hub curvature is a norm, so a negative one is not a low one.

    Recorded as the ``negative_kappa_counts_as_capped`` advisory on the exact-head
    acceptance review of #16028 (commit 4f60b028fc397fb38012beab0f22898d37f1d534):
    ``radius_is_capped`` is ``kappa <= ceiling``, so a directly constructed negative
    curvature satisfies every channel relation at once. The ceiling bound is met, the
    flag equals "radii at the ceiling", the re-derived predicate agrees the sample is
    capped, and the measured set is therefore empty, so the reciprocal ``allclose``
    passes vacuously. The bundle published 1e8 m as an honest near-zero curvature,
    which is the exact presentation diagnostic R4 was written against.
    ``compute_release_observables`` cannot emit one -- kappa is
    ``||v x a|| / |v||^3`` -- so this is the record's own boundary, and the record is
    where WP-1's attestation lives.
    """
    n = 5
    t = np.linspace(0.0, 1.0, n)
    zero = np.zeros(n)
    with pytest.raises(ValueError, match="non-negative"):
        ReleaseObservables(
            t,
            np.full(n, -5.0),
            zero,
            zero,
            zero,
            np.full(n, RADIUS_CEILING_M),
            np.ones(n, dtype=bool),
        )
    # One bad row among otherwise measurable curvatures names the curvature as the
    # cause instead of the flag: the predicate check alone would report a flag that
    # "must be the ceiling predicate" while the fabricated kappa is the real fault.
    mixed = np.full(n, 5.0)
    mixed[2] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        ReleaseObservables(
            t,
            mixed,
            zero,
            zero,
            zero,
            np.full(n, 0.2),
            np.zeros(n, dtype=bool),
        )


def test_zero_curvature_stays_a_capped_sample_and_not_an_invalid_one() -> None:
    """The domain guard is strict negativity, because zero is what caps a row.

    A stationary or straight hub has kappa = 0 by construction, and the ceiling exists
    precisely to publish that sample as unmeasurable. A guard written ``kappa <= 0``
    would refuse the module's own straight-line rows, so this pins the boundary from
    the permissive side.
    """
    n = 7
    t = np.linspace(0.0, 1.0, n)
    zero = np.zeros(n)
    obs = ReleaseObservables(
        t,
        zero,
        np.zeros(n),
        np.zeros(n),
        np.zeros(n),
        np.full(n, RADIUS_CEILING_M),
        np.ones(n, dtype=bool),
    )
    assert np.all(obs.radius_is_capped)
    np.testing.assert_array_equal(
        obs.radius_of_curvature_m, np.full(n, RADIUS_CEILING_M)
    )


def test_revealed_tag_stores_the_normalized_identity_and_a_registered_regime() -> None:
    """The released side agrees with the sealed side about what a label is.

    ``BlindedCoachTag`` stores the stripped ``trial_id``; ``RevealedCoachTag`` called the
    same ``_non_empty`` helper and discarded its result, so a revealed id kept its padding
    and no longer joined to the ``SwingTrialRecord.trial_id`` it reveals.
    """
    revealed = RevealedCoachTag(" t9 ", "CF")
    assert revealed.trial_id == "t9"
    with pytest.raises(ValueError, match="coach regime"):
        RevealedCoachTag("t9", "cf")
    assert RevealedCoachTag("t9", "CP").label == "CP"
