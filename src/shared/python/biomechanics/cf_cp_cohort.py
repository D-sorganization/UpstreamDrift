"""CF/CP WP-1 cohort design and coordinate-invariant observable contract (#16011)."""

from __future__ import annotations

import hashlib
import hmac
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
from src.config.parity_tolerances_loader import require_within_registered_budget

FloatArray: TypeAlias = npt.NDArray[np.float64]
BoolArray: TypeAlias = npt.NDArray[np.bool_]

#: Hub speed below which the hub counts as stationary, in m/s. Recorded as
#: ``cf_cp_cohort.hub_speed_floor_mps`` in ``parity_tolerances.yaml`` so the "is
#: the hub moving" floor is a governed budget, not a call-site literal:
#: :func:`compute_release_observables` refuses an ``epsilon`` above it, and this
#: is the only budget that public argument moves.
HUB_SPEED_FLOOR_MPS = 1e-8
#: Recorded hub curvature (``cf_cp_cohort.hub_curvature_floor_per_m``) below
#: which the path counts as straight, in 1/m. Kept separate from the speed
#: floor: curvature is an inverse metre, so sharing one literal made
#: ``RADIUS_CEILING_M`` the reciprocal of a speed instead of the reciprocal of a
#: curvature (#16011 diagnostic R4).
KAPPA_FLOOR_PER_M = 1e-8
#: Shaft vector below this length, in metres, is degenerate. Separate again:
#: metres, and it guards a different quantity from either rate or curvature.
SHAFT_MIN_LENGTH_M = 1e-8
#: Registrar-held blinding salt must be at least this long, so hashing the
#: two-value regime space cannot recover a label without the secret.
_MIN_SALT_CHARS = 16
#: The complete coach regime alphabet. Sealing outside it is a caller error.
COACH_REGIMES: tuple[str, ...] = ("CF", "CP")
#: Registered analytic-vs-finite-difference kappa tolerance for the CP fixture
#: (``cf_cp_cohort.cp_kappa_relative_error``; #16028 review finding 5). Measured
#: 2026-11-29 at the default tau_s/duration_s: max relative kappa error 0.0032
#: at dt=tau/20, 0.0050 at dt=tau/16, 0.0128 at dt=tau/10, 0.0757 at dt=tau/4.
CP_KAPPA_RTOL = 5e-3
#: Absolute companion for the CP hub-angle channel, in radians
#: (``cf_cp_cohort.cp_hub_angle_error_rad``). kappa and an arccos do not share an
#: error law: at the coarsest admitted grid the CP psi channel measures max
#: relative error 8.16e-3 (1.63x CP_KAPPA_RTOL) for a worst absolute error of
#: only 3.43e-4 rad, because the samples that fail are the near-zero angles
#: where the arccos argument is ill-conditioned. Measured 2026-11-30 at n=101; a
#: relative bound alone either rejects valid accuracy or, left out entirely,
#: leaves the channel unvalidated (diagnostic R3).
CP_ANGLE_ATOL_RAD = 1e-3
#: Minimum grid samples per ``tau_s`` that keeps CP_KAPPA_RTOL valid; sparser
#: grids silently stop matching the analytic expectation, which is exactly the
#: sampling a sparse capture pipeline produces. Recorded in the registry's
#: max-only arithmetic as ``cf_cp_cohort.cp_grid_dt_over_tau`` = 1/20.
CP_MIN_SAMPLES_PER_TAU = 20
#: Round-off allowance for the reciprocal binding that ties
#: ``radius_of_curvature_m`` to ``kappa_h_inv_m`` on uncapped rows. A bit-exact
#: equality would reject honest producers: ``1/(1/r)`` is one ulp off ``r`` for
#: many radii (measured 2026-11-30: 56,166 of a 400k log-uniform sweep drift by
#: at most 2.22e-16 relative, and the CF fixture's own default ``radius_m`` of
#: 0.45 is one of them). 1e-12 clears that noise ~4500x while every fabricated
#: radius measured at head 7e419a03cb sits four or more orders of magnitude
#: away. Recorded as ``cf_cp_cohort.radius_reciprocal_rtol`` so widening it is
#: a registry change, not a silent constant edit (#16011 diagnostic F5).
RADIUS_RECIP_RTOL = 1e-12


class AnatomicalHubLandmark(str, Enum):
    """Supported anatomical landmarks defining the proximal grip hub point."""

    LEFT_WRIST_JOINT_CENTER = "left_wrist_joint_center"
    MID_HANDS_CENTER = "mid_hands_center"
    RIGHT_WRIST_JOINT_CENTER = "right_wrist_joint_center"

    @property
    def description(self) -> str:
        """Return anatomical definition for this grip hub landmark."""
        return _LANDMARKS[self]

    @classmethod
    def validate(cls, value: AnatomicalHubLandmark | str) -> AnatomicalHubLandmark:
        """Validate and coerce an anatomical hub landmark identifier."""
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip())
        except ValueError as exc:
            raise ValueError(f"Unknown anatomical hub landmark: {value!r}") from exc


_LANDMARKS = {
    AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER: "Lead wrist joint center.",
    AnatomicalHubLandmark.MID_HANDS_CENTER: "Midpoint between grip hand centers.",
    AnatomicalHubLandmark.RIGHT_WRIST_JOINT_CENTER: "Trail wrist joint center.",
}


def _non_empty(name: str, value: str) -> str:
    """Validate that a string field is non-empty after stripping whitespace."""
    cleaned = str(value).strip()
    if not cleaned:
        raise ValueError(f"{name} must be a non-empty string")
    return cleaned


def _is_hex64(value: str) -> bool:
    """Return True when a string is exactly one SHA-256 hex digest."""
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def _registered_regime(name: str, value: str) -> str:
    """Normalize a coach label and require it to be one of the sealed regimes.

    ``unblind`` recovers a label by probing ``COACH_REGIMES`` only, so a label outside
    that alphabet seals into a tag that can never be released even under the correct
    salt and an attesting lock. Enforcing it at both entry points keeps the seal/release
    round trip total instead of deferring the failure to unblind time.
    """
    cleaned = _non_empty(name, value)
    if cleaned not in COACH_REGIMES:
        raise ValueError(
            f"{name} must be one of the registered coach regimes {COACH_REGIMES}, "
            f"got {value!r}; unblind can only recover a label from that alphabet"
        )
    return cleaned


def _in_range(name: str, value: float, low: float, high: float = math.inf) -> float:
    """Validate that a scalar float is finite and within [low, high]."""
    val = float(value)
    if not math.isfinite(val) or val < low or val > high:
        raise ValueError(f"{name} must be finite in [{low}, {high}], got {value!r}")
    return val


def _ro_arr(name: str, values: npt.ArrayLike, ndim: int) -> FloatArray:
    """Copy array inputs into a finite, read-only float64 ndarray."""
    arr = np.asarray(values, dtype=np.float64).copy()
    if arr.ndim != ndim or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite {ndim}D array")
    arr.setflags(write=False)
    return arr


def _validate_traj(
    times_s: npt.ArrayLike,
    hub_pos_m: npt.ArrayLike,
    head_pos_m: npt.ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate strictly increasing time and non-degenerate 3D trajectories."""
    t = _ro_arr("times_s", times_s, 1)
    hub, head = _ro_arr("hub_pos_m", hub_pos_m, 2), _ro_arr("head_pos_m", head_pos_m, 2)
    if t.size < 3 or np.any(np.diff(t) <= 0.0):
        raise ValueError("times_s must contain >= 3 strictly increasing samples")
    if hub.shape != (t.size, 3) or head.shape != (t.size, 3):
        raise ValueError("hub_pos_m and head_pos_m must have shape (N, 3)")
    if np.any(np.linalg.norm(head - hub, axis=1) <= SHAFT_MIN_LENGTH_M):
        raise ValueError("Degenerate shaft vector: ||head - hub|| <= epsilon")
    return t, hub, head


def _uniform_grid(duration_s: float, n_samples: int) -> FloatArray:
    """Validate fixture duration and sample count and return a uniform grid."""
    dur = _in_range("duration_s", duration_s, 1e-4)
    if n_samples < 5:
        raise ValueError("n_samples must be >= 5")
    return np.linspace(0.0, dur, n_samples, dtype=np.float64)


#: A stationary or straight-line hub has zero curvature, hence unbounded
#: radius. WP-1 defines the release contract, so it fixes the representation
#: here: the radius is capped at this finite ceiling and flagged, rather than
#: emitting ``inf`` into a payload that JSON must serialize with
#: ``allow_nan=False`` (address and top-of-backswing both hit this). It is the
#: reciprocal of the registered curvature floor, so it is a numeric guard against
#: a divide by (near) zero -- not a claim that 1e8 m is a plausible hub radius.
#: Consumers must read ``ReleaseObservables.radius_is_capped`` rather than treat
#: every published radius as a measurement.
RADIUS_CEILING_M = 1.0 / KAPPA_FLOOR_PER_M


def _curvature_floor(floor_per_m: float) -> float:
    """Return the curvature floor while it stays inside its recorded budget.

    A higher floor caps more samples at the ceiling and zeroes more curvature,
    so the registry records it as an upper bound and a call site cannot widen it
    (#15794 enforcement pattern; #16011).
    """
    return require_within_registered_budget(
        _in_range("floor_per_m", floor_per_m, 1e-15),
        "cf_cp_cohort",
        "hub_curvature_floor_per_m",
        parameter="floor_per_m",
    )


def _ceiling_kappa_per_m(floor_per_m: float) -> float:
    """Return the curvature at or below which a radius publishes as the ceiling.

    A tightened ``floor_per_m`` reclassifies samples as measured, but it cannot
    lift the publication ceiling: ``RADIUS_CEILING_M`` is the reciprocal of the
    recorded curvature floor, so the ceiling bound is the wider of the two and
    every admitted floor ends on the same capped sample set (#16011).
    """
    return max(_curvature_floor(floor_per_m), KAPPA_FLOOR_PER_M)


def _safe_radius(
    kappa: FloatArray, floor_per_m: float = KAPPA_FLOOR_PER_M
) -> FloatArray:
    """Convert hub curvature kappa_H to radius, capped at the registered ceiling.

    The reciprocal is taken of the cap curvature rather than of the raw kappa,
    which makes the ceiling structural instead of a second branch that has to be
    kept in step with the flag: ``_ceiling_kappa_per_m`` never falls below the
    recorded floor, so no admitted ``floor_per_m`` can publish a radius above
    ``RADIUS_CEILING_M`` (#16011).
    """
    cap_kappa = _ceiling_kappa_per_m(floor_per_m)
    return 1.0 / np.maximum(kappa, cap_kappa)


def radius_is_capped(
    kappa: FloatArray, floor_per_m: float = KAPPA_FLOOR_PER_M
) -> BoolArray:
    """Mark the samples whose radius is the ceiling, not a measured curvature.

    This is a floor test, so it is only sound on a curvature, which is a norm and
    therefore non-negative; :meth:`ReleaseObservables.__post_init__` refuses a
    negative sample rather than letting it read here as a capped measurement.
    """
    return np.asarray(kappa, dtype=float) <= _ceiling_kappa_per_m(floor_per_m)


@dataclass(frozen=True, slots=True)
class GolferCovariates:
    """Golfer anthropometric and performance covariates for stratification."""

    handicap_index: float
    clubhead_speed_mps: float
    height_m: float
    skill_tier: str
    club_type: str | None = None

    def __post_init__(self) -> None:
        """Fail closed on non-finite or out-of-range golfer covariates."""
        s = object.__setattr__
        for k, lo, hi in (
            ("handicap_index", -15.0, 54.0),
            ("clubhead_speed_mps", 1e-6, math.inf),
            ("height_m", 0.5, 2.6),
        ):
            s(self, k, _in_range(k, getattr(self, k), lo, hi))
        s(self, "skill_tier", _non_empty("skill_tier", self.skill_tier))
        if self.club_type is not None:
            s(self, "club_type", _non_empty("club_type", self.club_type))


def _lock_attestation(salt: str, manifest_digest: str) -> str:
    """Return the registrar HMAC-SHA256 binding one salt to a manifest digest."""
    if len(salt) < _MIN_SALT_CHARS:
        raise ValueError(
            f"the cohort lock salt must be a registrar-held secret of at least "
            f"{_MIN_SALT_CHARS} characters; a lock anyone can name is not a gate"
        )
    return hmac.new(salt.encode(), manifest_digest.encode(), hashlib.sha256).hexdigest()


@dataclass(frozen=True, slots=True)
class CohortLock:
    """Registrar-issued attestation over one exact sealed manifest.

    ``entries`` are the ``"<trial_id>:<digest_label>"`` rows that were sealed,
    ``manifest_digest`` is their SHA-256 and ``attestation`` is an HMAC of that
    digest under the registrar salt. Two properties are enforced rather than
    asserted: the digest is recomputed over ``entries``, so it cannot describe a
    different manifest than the one it ships with (which is what stops a lock
    authorising a cohort re-sealed under different regime assignments), and the
    attestation can only be produced by a holder of the salt, so the analyst who
    already has the sealed digests cannot mint the artifact that gates
    ``unblind``. Whoever holds the salt can still mint locks -- that holder is the
    registrar, and blinding therefore rests on the secret, not on this class.
    """

    manifest_digest: str
    entries: tuple[str, ...]
    attestation: str

    def __post_init__(self) -> None:
        """Require a digest that covers unique, well-formed rows, plus an HMAC."""
        if not _is_hex64(self.manifest_digest):
            raise ValueError("manifest_digest must be a 64-character hex digest")
        rows = tuple(self.entries)
        if not rows:
            raise ValueError("entries must not be empty")
        if len(set(rows)) != len(rows):
            raise ValueError("entries must be unique")
        for row in rows:
            tid, _, digest = row.rpartition(":")
            if not tid.strip() or not _is_hex64(digest):
                raise ValueError(
                    f"entry must be '<trial_id>:<64-hex-digest>' got {row!r}"
                )
        rows = tuple(sorted(rows))
        recomputed = hashlib.sha256("\n".join(rows).encode()).hexdigest()
        if not hmac.compare_digest(recomputed, self.manifest_digest.lower()):
            raise ValueError("manifest_digest does not cover the entries in this lock")
        if not _is_hex64(self.attestation):
            raise ValueError("attestation must be a 64-character hex digest")
        object.__setattr__(self, "entries", rows)

    @classmethod
    def from_tags(cls, tags: Sequence[BlindedCoachTag], *, salt: str) -> CohortLock:
        """Attest the lock over the exact manifest these sealed tags form.

        ``salt`` is the registrar-held secret used for :meth:`BlindedCoachTag.seal`.
        Issuing a lock is a registrar operation: without it there is nothing to
        tell an analyst-authored lock from an approved one.
        """
        if not tags:
            raise ValueError("a lock needs at least one sealed tag")
        ids = [tag.trial_id for tag in tags]
        if len(set(ids)) != len(ids):
            raise ValueError("sealed manifest trial ids must be unique")
        rows = tuple(sorted(f"{tag.trial_id}:{tag.digest_label}" for tag in tags))
        digest = hashlib.sha256("\n".join(rows).encode()).hexdigest()
        return cls(digest, rows, _lock_attestation(salt, digest))

    def attests(self, tag: BlindedCoachTag) -> bool:
        """Return True when this lock seals exactly ``tag``'s id and digest."""
        return f"{tag.trial_id}:{tag.digest_label}" in self.entries

    def verifies_under(self, salt: str) -> bool:
        """Return True when this lock was issued under the registrar salt."""
        return hmac.compare_digest(
            self.attestation, _lock_attestation(salt, self.manifest_digest)
        )


@dataclass(frozen=True, slots=True)
class RevealedCoachTag:
    """Coach regime label released against a verified cohort lock."""

    trial_id: str
    label: str

    def __post_init__(self) -> None:
        """Store the normalized identifier and require a registered regime."""
        s = object.__setattr__
        s(self, "trial_id", _non_empty("trial_id", self.trial_id))
        s(self, "label", _registered_regime("label", self.label))


@dataclass(frozen=True, slots=True)
class BlindedCoachTag:
    """Sealed coach regime tag carrying a digest only, never the plaintext.

    The analyst-facing object holds no label attribute at all: the regime is
    recovered only by presenting the registrar's salt together with a
    :class:`CohortLock` that both attests this trial's sealed manifest and
    verifies under that same salt.
    """

    trial_id: str
    digest_label: str

    def __post_init__(self) -> None:
        """Enforce non-empty identifiers and a hex digest label."""
        s = object.__setattr__
        s(self, "trial_id", _non_empty("trial_id", self.trial_id))
        if not _is_hex64(self.digest_label):
            raise ValueError("digest_label must be a 64-character hex digest")

    @staticmethod
    def _digest(trial_id: str, coach_label: str, salt: str) -> str:
        """Return the sealed digest for one trial under the registrar salt."""
        return hashlib.sha256(f"{salt}:{trial_id}:{coach_label}".encode()).hexdigest()

    @classmethod
    def seal(cls, trial_id: str, coach_label: str, *, salt: str) -> BlindedCoachTag:
        """Seal a coach regime under a registrar-held salt.

        An empty or short salt makes a two-value label space enumerable by
        hashing both candidates, so the salt length is a floor, not a hint. The
        label must come from ``COACH_REGIMES``, otherwise the tag it produces is
        sealed forever: :meth:`unblind` only probes that alphabet.
        """
        tid = _non_empty("trial_id", trial_id)
        lbl = _registered_regime("coach_label", coach_label)
        if len(salt) < _MIN_SALT_CHARS:
            raise ValueError(
                f"salt must be a registrar-held secret of at least "
                f"{_MIN_SALT_CHARS} characters; a short salt makes the "
                f"two-value label space enumerable by hashing both labels"
            )
        return cls(tid, cls._digest(tid, lbl, salt))

    def unblind(self, *, salt: str, lock: CohortLock) -> RevealedCoachTag:
        """Reveal the regime for this trial against the attesting cohort lock."""
        if not lock.attests(self):
            raise RuntimeError(
                f"trial {self.trial_id!r} digest is not attested by lock "
                f"{lock.manifest_digest[:12]}"
            )
        if len(salt) < _MIN_SALT_CHARS:
            raise RuntimeError("unblinding requires the registrar-held salt")
        if not lock.verifies_under(salt):
            raise RuntimeError(
                f"cohort lock was not issued under the registrar salt "
                f"(manifest {lock.manifest_digest[:12]})"
            )
        for candidate in COACH_REGIMES:
            if self._digest(self.trial_id, candidate, salt) == self.digest_label:
                return RevealedCoachTag(self.trial_id, candidate)
        raise RuntimeError(
            "no registered coach regime matches the sealed digest under this salt"
        )


def hub_position_m(
    hub_landmark: AnatomicalHubLandmark | str,
    left_wrist_m: npt.ArrayLike,
    right_wrist_m: npt.ArrayLike,
) -> FloatArray:
    """Return the hub track named by ``hub_landmark`` from the two wrist tracks.

    This is the one place the anatomical hub choice is resolved, so the
    landmark that a trial records actually selects the geometry that WP-2
    integrates (#16011 review finding 4).
    """
    lm = AnatomicalHubLandmark.validate(hub_landmark)
    left = np.asarray(left_wrist_m, dtype=float)
    right = np.asarray(right_wrist_m, dtype=float)
    if left.ndim != 2 or left.shape[1] != 3 or right.shape != left.shape:
        raise ValueError("wrist tracks must be matching (N, 3) arrays")
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError("wrist tracks contain non-finite values")
    if lm is AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER:
        return left.copy()
    if lm is AnatomicalHubLandmark.RIGHT_WRIST_JOINT_CENTER:
        return right.copy()
    return 0.5 * (left + right)


@dataclass(frozen=True, slots=True)
class SwingTrialRecord:
    """Validated swing trial record with blinded tag and trajectories.

    Both wrist tracks are required. ``hub_landmark`` is the contrast variable the
    CF/CP cohort turns on, and a volunteered hub cannot be checked against it, so
    the record re-derives the hub from the tracks the landmark names and refuses a
    mismatch or a missing pair (#16011 diagnostic R1). Those tracks are stored as
    read-only copies like the other four arrays: an attestation is worthless if the
    caller can edit the evidence behind it after construction.
    """

    trial_id: str
    golfer_id: str
    hub_landmark: AnatomicalHubLandmark
    covariates: GolferCovariates
    coach_tag: BlindedCoachTag
    times_s: FloatArray
    hub_pos_m: FloatArray
    head_pos_m: FloatArray
    left_wrist_m: FloatArray | None = None
    right_wrist_m: FloatArray | None = None

    def __post_init__(self) -> None:
        """Validate identifiers, landmark, strictly increasing time, and 3D shape."""
        tid = _non_empty("trial_id", self.trial_id)
        gid = _non_empty("golfer_id", self.golfer_id)
        if self.coach_tag.trial_id != tid:
            raise ValueError("coach_tag.trial_id must match trial_id")
        lm = AnatomicalHubLandmark.validate(self.hub_landmark)
        t, hub, head = _validate_traj(self.times_s, self.hub_pos_m, self.head_pos_m)
        left_w, right_w = self.left_wrist_m, self.right_wrist_m
        if left_w is None or right_w is None:
            raise ValueError(
                "wrist tracks must both be recorded: hub_pos_m is only verifiable "
                "against the tracks the declared hub landmark is defined from"
            )
        left_w = _ro_arr("left_wrist_m", left_w, 2)
        right_w = _ro_arr("right_wrist_m", right_w, 2)
        selected = hub_position_m(lm, left_w, right_w)
        if not np.array_equal(selected, hub):
            raise ValueError(
                f"hub_pos_m does not match the {lm.value} hub track derived "
                f"from the supplied wrist tracks"
            )
        updates = {
            "trial_id": tid,
            "golfer_id": gid,
            "hub_landmark": lm,
            "times_s": t,
            "hub_pos_m": hub,
            "head_pos_m": head,
            "left_wrist_m": left_w,
            "right_wrist_m": right_w,
        }
        for k, v in updates.items():
            object.__setattr__(self, k, v)


@dataclass(frozen=True, slots=True)
class CohortSplit:
    """Discovery and held-out splits with strict zero golfer overlap."""

    discovery: tuple[SwingTrialRecord, ...]
    held_out: tuple[SwingTrialRecord, ...]
    seed: int
    held_out_fraction: float

    def __post_init__(self) -> None:
        """Fail closed if splits are empty, invalid, or share any golfer_id."""
        if not self.discovery or not self.held_out:
            raise ValueError("discovery and held_out splits must both be non-empty")
        _in_range("held_out_fraction", self.held_out_fraction, 1e-6, 1.0 - 1e-6)
        d_ids = {r.golfer_id for r in self.discovery}
        h_ids = {r.golfer_id for r in self.held_out}
        if d_ids & h_ids:
            raise ValueError(f"Golfer overlap between splits: {sorted(d_ids & h_ids)}")
        t_ids = [r.trial_id for r in (*self.discovery, *self.held_out)]
        if len(set(t_ids)) != len(t_ids):
            raise ValueError("Duplicate trial_id found across cohort split")

    @property
    def realized_held_out_fraction(self) -> float:
        """Golfer-level hold-out fraction this split actually achieved.

        Derived from the records, never asserted: ``held_out_fraction`` keeps
        what the caller requested, while quantization to whole golfers may
        realize a different value (2 golfers @ 0.30 realizes 0.50), which
        downstream concordance claims must cite (#16028 review finding 5).
        """
        d_ids = {r.golfer_id for r in self.discovery}
        h_ids = {r.golfer_id for r in self.held_out}
        return len(h_ids) / (len(d_ids) + len(h_ids))


def split_cohort_by_golfer(
    trials: Sequence[SwingTrialRecord],
    *,
    held_out_fraction: float = 0.3,
    seed: int = 42,
) -> CohortSplit:
    """Split swing trials into discovery and held-out sets at the golfer level."""
    if not trials:
        raise ValueError("trials must be non-empty")
    _in_range("held_out_fraction", held_out_fraction, 1e-6, 1.0 - 1e-6)
    if len({r.trial_id for r in trials}) != len(trials):
        raise ValueError("trials must have unique trial_id values")
    golfers = sorted({r.golfer_id for r in trials})
    if len(golfers) < 2:
        raise ValueError("Cohort split requires at least two distinct golfers")
    perm = np.random.default_rng(seed).permutation(len(golfers))
    n_held = max(1, min(len(golfers) - 1, round(len(golfers) * held_out_fraction)))
    held_ids = {golfers[int(idx)] for idx in perm[:n_held]}
    realized = len(held_ids) / len(golfers)
    if abs(realized - held_out_fraction) > 0.5 / len(golfers):
        raise ValueError(
            f"held_out_fraction={held_out_fraction} is not realizable with "
            f"{len(golfers)} golfers: the nearest golfer-level split realizes "
            f"{realized:.3f}; rounding to whole golfers cannot land within "
            f"half a golfer of the request"
        )
    disc = tuple(r for r in trials if r.golfer_id not in held_ids)
    held = tuple(r for r in trials if r.golfer_id in held_ids)
    return CohortSplit(disc, held, seed, held_out_fraction)


#: The measured float channels of one release-observable bundle.
_OBS_CHANNELS: tuple[str, ...] = (
    "kappa_h_inv_m",
    "psi_hub_rad",
    "shaft_rotation_rate_rad_s",
    "hub_rotation_rate_rad_s",
    "radius_of_curvature_m",
)


@dataclass(frozen=True, slots=True)
class ReleaseObservables:
    """Coordinate-invariant SE(3) kinematic observables along a swing.

    ``radius_is_capped`` travels with the radii instead of being re-derived by
    each consumer: a serialized payload is JSON-safe either way, so without the
    flag a reader cannot tell a measured radius from the numeric ceiling
    (#16011 diagnostic R4).
    """

    times_s: FloatArray
    kappa_h_inv_m: FloatArray
    psi_hub_rad: FloatArray
    shaft_rotation_rate_rad_s: FloatArray
    hub_rotation_rate_rad_s: FloatArray
    radius_of_curvature_m: FloatArray
    radius_is_capped: BoolArray

    def __post_init__(self) -> None:
        """Require one sample axis, finite read-only channels, and a radius
        that is the reciprocal of the curvature it ships beside.

        The channels are stored as read-only copies exactly like
        :attr:`SwingTrialRecord.left_wrist_m`: the bundle is the released
        artifact, so a caller who still holds the list or array it passed in
        must not be able to edit the evidence after the validation ran.
        """
        t = _ro_arr("times_s", self.times_s, 1)
        n = t.size
        if n < 3:
            raise ValueError("observables need at least 3 samples")
        channels = {
            name: _ro_arr(name, getattr(self, name), 1) for name in _OBS_CHANNELS
        }
        capped = np.asarray(self.radius_is_capped, dtype=bool).copy()
        capped.setflags(write=False)
        for name, arr in (*channels.items(), ("radius_is_capped", capped)):
            if arr.shape != (n,):
                raise ValueError(f"{name} must be a length-{n} array matching times_s")
        kappa = channels["kappa_h_inv_m"]
        radii = channels["radius_of_curvature_m"]
        if np.any(kappa < 0.0):
            raise ValueError(
                "kappa_h_inv_m must be non-negative; hub curvature is "
                "||v x a|| / ||v||^3, so a negative sample is not a small curvature "
                "but an invalid one, and radius_is_capped would report it as capped "
                "and publish the ceiling in its place (#16011 review advisory)"
            )
        if np.any(radii > RADIUS_CEILING_M):
            raise ValueError(
                f"radius_of_curvature_m must stay at or below the registered ceiling "
                f"{RADIUS_CEILING_M:g} m; a larger value is a near-zero curvature and "
                f"has to ship capped, never as a measurement"
            )
        if not np.array_equal(capped, radii == RADIUS_CEILING_M):
            raise ValueError(
                "radius_is_capped must mark exactly the samples published at the "
                "registered ceiling, so a payload cannot present 1e8 m as a "
                "measured radius by clearing the flag"
            )
        expected_capped = radius_is_capped(kappa)
        if not np.array_equal(capped, expected_capped):
            raise ValueError(
                "radius_is_capped must be the ceiling predicate of the "
                "kappa_h_inv_m this bundle ships; a flag set over a measurable "
                "curvature hides a real radius as a ceiling"
            )
        measured = ~expected_capped
        if not np.allclose(
            radii[measured], 1.0 / kappa[measured], rtol=RADIUS_RECIP_RTOL, atol=0.0
        ):
            raise ValueError(
                "radius_of_curvature_m must be the reciprocal of the curvature on "
                f"the same row within rtol {RADIUS_RECIP_RTOL:g}; a radius unbound "
                "from kappa_h_inv_m is not the release observable WP-1 certifies"
            )
        for name, arr in (
            ("times_s", t),
            *channels.items(),
            ("radius_is_capped", capped),
        ):
            object.__setattr__(self, name, arr)


def compute_release_observables(
    times_s: npt.ArrayLike,
    hub_pos_m: npt.ArrayLike,
    head_pos_m: npt.ArrayLike,
    *,
    epsilon: float = HUB_SPEED_FLOOR_MPS,
) -> ReleaseObservables:
    """Compute SE(3)-invariant hub curvature, shaft angle, and rotation rates.

    ``epsilon`` is the hub-speed floor in m/s and nothing else; the curvature and
    shaft budgets are the module constants that carry those units. It may only be
    tightened below the recorded ``cf_cp_cohort.hub_speed_floor_mps`` budget: a
    wider floor reclassifies a real swing as stationary and returns an all-zero
    measurement bundle that still serializes, which is exactly the call-site
    widening the parity registry exists to refuse (#15794 pattern, #16011).
    """
    eps = require_within_registered_budget(
        _in_range("epsilon", epsilon, 1e-15),
        "cf_cp_cohort",
        "hub_speed_floor_mps",
        parameter="epsilon",
    )
    t, hub, head = _validate_traj(times_s, hub_pos_m, head_pos_m)
    shaft = head - hub
    s_hat = shaft / np.linalg.norm(shaft, axis=1, keepdims=True)
    shaft_rate = np.linalg.norm(np.gradient(s_hat, t, axis=0, edge_order=2), axis=1)
    v_h = np.gradient(hub - hub[0:1], t, axis=0, edge_order=2)
    a_h = np.gradient(v_h, t, axis=0, edge_order=2)
    speed = np.linalg.norm(v_h, axis=1)
    cross_norm = np.linalg.norm(np.cross(v_h, a_h), axis=1)
    moving = speed > eps
    safe_v = np.where(moving, speed, 1.0)
    kappa = np.where(moving, cross_norm / (safe_v**3), 0.0)
    hub_rate = np.where(moving, cross_norm / (safe_v**2), 0.0)
    v_hat = np.where(moving[:, None], v_h / safe_v[:, None], 0.0)
    dot = np.clip(np.sum(v_hat * s_hat, axis=1), -1.0, 1.0)
    psi = np.where(moving, np.arccos(dot), 0.0)
    capped = radius_is_capped(kappa)
    rad = _safe_radius(kappa)
    return ReleaseObservables(t, kappa, psi, shaft_rate, hub_rate, rad, capped)


@dataclass(frozen=True, slots=True)
class AnalyticTrajectoryFixture:
    """Synthetic analytic swing trajectory bundled with expected observables."""

    regime: str
    times_s: FloatArray
    hub_pos_m: FloatArray
    head_pos_m: FloatArray
    expected: ReleaseObservables


def build_analytic_circular_cf_fixture(
    radius_m: float = 0.45,
    omega_rad_s: float = 12.0,
    shaft_length_m: float = 1.10,
    duration_s: float = 0.25,
    n_samples: int = 251,
) -> AnalyticTrajectoryFixture:
    """Generate a steady circular CF trajectory with exact observables."""
    r = _in_range("radius_m", radius_m, 1e-4)
    w = _in_range("omega_rad_s", omega_rad_s, 1e-4)
    length = _in_range("shaft_length_m", shaft_length_m, 1e-4)
    t = _uniform_grid(duration_s, n_samples)
    er = np.column_stack((np.cos(w * t), np.sin(w * t), np.zeros_like(t)))
    ones = np.ones(n_samples, dtype=np.float64)
    k_arr, p_arr = (1.0 / r) * ones, (0.5 * math.pi) * ones
    exp = ReleaseObservables(
        t, k_arr, p_arr, w * ones, w * ones, r * ones, radius_is_capped(k_arr)
    )
    return AnalyticTrajectoryFixture("cf", t, r * er, (r + length) * er, exp)


def build_analytic_tight_cp_fixture(
    vx_mps: float = 4.0,
    vy_mps: float = 8.0,
    tau_s: float = 0.04,
    shaft_omega_rad_s: float = 18.0,
    shaft_length_m: float = 1.10,
    duration_s: float = 0.20,
    n_samples: int = 201,
) -> AnalyticTrajectoryFixture:
    """Generate a tight CP pull-turn trajectory with sharp curvature spike."""
    vx, vy = _in_range("vx_mps", vx_mps, 1e-4), _in_range("vy_mps", vy_mps, 1e-4)
    tau = _in_range("tau_s", tau_s, 1e-4)
    length = _in_range("shaft_length_m", shaft_length_m, 1e-4)
    t = _uniform_grid(duration_s, n_samples)
    dt_s = duration_s / (n_samples - 1)
    if dt_s * CP_MIN_SAMPLES_PER_TAU > tau:
        raise ValueError(
            f"CP fixture grid is too sparse: dt={dt_s:.3e}s provides only "
            f"{tau / dt_s:.1f} samples per tau_s={tau:.3e}, below the "
            f"minimum {CP_MIN_SAMPLES_PER_TAU} needed to keep the registered "
            f"kappa rtol {CP_KAPPA_RTOL:g}"
        )
    t_peak = 0.5 * float(t[-1])
    u = (t - t_peak) / tau
    hub_y = vy * tau * (np.logaddexp(u, -u) - math.log(2.0))
    hub = np.column_stack((vx * (t - t_peak), hub_y, np.zeros_like(t)))
    theta_s = (math.pi / 6.0) + shaft_omega_rad_s * (t - t_peak)
    s_hat = np.column_stack((np.cos(theta_s), np.sin(theta_s), np.zeros_like(t)))
    vy_t = vy * np.tanh(u)
    speed = np.hypot(vx, vy_t)
    cross_z = np.abs(vx * (vy / tau) / (np.cosh(u) ** 2))
    kappa = cross_z / (speed**3)
    dot = np.clip((vx * s_hat[:, 0] + vy_t * s_hat[:, 1]) / speed, -1.0, 1.0)
    psi = np.arccos(dot)
    s_rate = np.full(n_samples, abs(shaft_omega_rad_s))
    h_rate = cross_z / (speed**2)
    exp = ReleaseObservables(
        t, kappa, psi, s_rate, h_rate, _safe_radius(kappa), radius_is_capped(kappa)
    )
    return AnalyticTrajectoryFixture("cp", t, hub, hub + length * s_hat, exp)
