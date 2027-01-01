"""Fit physical grip frames before a controlled wrist trajectory study (#17983)."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles.wrist_rom import (
    WristAudit,
    audit_trajectory,
    evaluate_rom,
    wrist_array,
)

from .conventions import finite_scalar
from .joint_conventions import orientations_to_matrix

Array = NDArray[np.float64]
_IMPACT_M, _IMPACT_RAD = 0.005, np.deg2rad(1.0)


@dataclass(frozen=True, slots=True)
class GripObservation:
    """Frame-local FK output. Left then right in WP2 flexion, deviation, roll order."""

    wrists_rad: Array
    hand_in_club: Array
    clubhead_error_m: Array
    clubhead_error_rad: Array


@dataclass(frozen=True, slots=True)
class RefitAudit:
    """Whole trajectory constraints and the two errors at the declared impact."""

    wrist: WristAudit
    impact: int
    impact_m: float
    impact_rad: float

    @property
    def passed(self) -> bool:
        """Require both hands throughout and both inclusive impact bounds."""
        return bool(
            self.wrist.within_limits
            and 0 <= self.impact_m <= _IMPACT_M
            and 0 <= self.impact_rad <= _IMPACT_RAD
        )


@dataclass(frozen=True, slots=True)
class RefitRun:
    """Independent solve, retaining a failed verdict for comparison."""

    q_rad: Array
    audit: RefitAudit
    trail_stiffness: float
    roll_weight: float
    smoothing_weight: float


@dataclass(frozen=True, slots=True)
class GripStudy:
    """The full fit and three one-factor ablations in the same grip frames."""

    frames: Array
    trail: str
    full: RefitRun
    no_trail: RefitRun
    equal_weights: RefitRun
    no_smoothing: RefitRun


def _freeze(a: Array) -> Array:
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def _poses(value: Array) -> Array:
    poses = wrist_array(value, "hand poses")
    if poses.ndim != 4 or poses.shape[1:] != (2, 4, 4):
        raise ValueError("expected (frames, 2, 4, 4) hand transforms")
    if not np.all(poses[:, :, 3] == [0, 0, 0, 1]):
        raise ValueError("expected homogeneous hand transforms")
    orientations_to_matrix(poses[:, :, :3, :3], "matrix")
    return poses


def fit_grip_frames(address_in_club: Array) -> Array:
    """Fit two fixed club-from-hand transforms to calibrated address samples."""
    poses = _poses(address_in_club)
    frames = np.tile(np.eye(4), (2, 1, 1))
    for side in (0, 1):
        samples = Rotation.from_matrix(poses[:, side, :3, :3])
        mean = samples.mean()
        if np.any((mean.inv() * samples).magnitude() >= np.pi / 2):
            raise ValueError("ambiguous address orientation")
        frames[side, :3, :3] = mean.as_matrix()
        frames[side, :3, 3] = poses[:, side, :3, 3].mean(axis=0)
    return _freeze(_poses(frames[None])[0])


def _check_impact(impact: int, n: int) -> None:
    if type(impact) is not int or not 0 <= impact < n:
        raise ValueError("expected an impact index in the measured trajectory")


def _residuals(
    obs: GripObservation, frames: Array, n: int
) -> tuple[Array, Array, Rotation]:
    if not isinstance(obs, GripObservation):
        raise TypeError("expected a GripObservation")
    hands = _poses(obs.hand_in_club)
    angles = wrist_array(obs.wrists_rad, "bilateral angles")
    if len(hands) != n or angles.shape != (n, 2, 3):
        raise ValueError("unaligned hand or wrist trajectory")
    delta = hands[:, :, :3, 3] - frames[:, :3, 3]
    relative = frames[:, :3, :3].transpose(0, 2, 1) @ hands[:, :, :3, :3]
    return angles, delta, Rotation.from_matrix(relative.reshape(-1, 3, 3))


def audit_refit(obs: GripObservation, frames: Array, *, impact: int) -> RefitAudit:
    """Score raw FK against fixed address frames without trimming the endpoints."""
    if not isinstance(obs, GripObservation):
        raise TypeError("expected a GripObservation")
    xyz = wrist_array(obs.clubhead_error_m, "clubhead position")
    angle = wrist_array(obs.clubhead_error_rad, "clubhead angle")
    if xyz.ndim != 2:
        raise ValueError("expected frame-by-3 clubhead offsets")
    _check_impact(impact, len(xyz))
    fixed = _poses(wrist_array(frames, "grip frames")[None])[0]
    wrists, delta, twist = _residuals(obs, fixed, len(xyz))
    audit = audit_trajectory(
        left_rad=wrists[:, 0],
        right_rad=wrists[:, 1],
        bushing_m=delta,
        bushing_rad=twist.magnitude().reshape(len(xyz), 2),
        clubhead_error_m=xyz,
        clubhead_error_rad=angle,
    )
    return RefitAudit(
        audit, impact, float(np.hypot.reduce(xyz[impact])), abs(float(angle[impact]))
    )


def _pattern(n: int, d: int, width: int) -> sparse.csr_matrix:
    """FK is frame-local. Each second difference couples just three samples."""
    local = sparse.kron(sparse.eye(n), np.ones((width, d)))
    stencil = sparse.diags([1, 1, 1], [0, 1, 2], shape=(n - 2, n))
    return sparse.vstack([local, sparse.kron(stencil, sparse.eye(d))], format="csr")


def refit_study(
    seed_rad: Array,
    address_in_club: Array,
    forward: Callable[[Array], GripObservation],
    *,
    impact: int,
    trail: str,
    trail_stiffness: float = 1.0,
    roll_weight: float = 0.25,
    smoothing_weight: float = 1.0,
) -> GripStudy:
    """Run four independent sparse, uniformly sampled kinematic fits.

    The pure FK callback maps each pose to observations at that same frame.
    The result keeps every gate verdict. Only a passing full fit can proceed.
    """
    seed = wrist_array(seed_rad, "joint seed").copy()
    if seed.ndim != 2 or len(seed) < 3 or not callable(forward):
        raise ValueError("expected at least three joint rows and a forward model")
    if trail not in ("L", "R"):
        raise ValueError("specify trail hand L or R")
    for weight in (trail_stiffness, roll_weight, smoothing_weight):
        if finite_scalar(weight, "weight") <= 0:
            raise ValueError("full-fit weights must be positive")
    n, d = seed.shape
    _check_impact(impact, n)
    frames = fit_grip_frames(address_in_club)
    side = int(trail == "R")
    # Per frame: seed, four head errors, then six bushing, two wrist
    # preferences and one coupled penalty per hand.
    pattern = _pattern(n, d, d + 4 + 2 * (6 + 2 + 1))

    def solve(trail_scale: float, roll: float, smoothing: float) -> RefitRun:
        spring = np.ones((2, 1))
        spring[side] = np.sqrt(trail_scale)

        def residual(x: Array) -> Array:
            q = x.reshape(seed.shape)
            obs = forward(_freeze(q))
            angles, displacement, rotation = _residuals(obs, frames, n)
            twist = rotation.as_rotvec().reshape(n, 2, 3)
            xyz = wrist_array(obs.clubhead_error_m, "clubhead translation")
            rad = wrist_array(obs.clubhead_error_rad, "clubhead angle")
            if xyz.shape != (n, 3) or rad.shape != (n,) or np.any(abs(rad) > np.pi):
                raise ValueError(
                    "expected aligned clubhead positions and principal angles"
                )
            penalties = np.column_stack(
                [evaluate_rom(a).penalty for a in angles.transpose(1, 0, 2)]
            )
            local = np.column_stack(
                (
                    q - seed,
                    xyz / _IMPACT_M,
                    rad / _IMPACT_RAD,
                    (spring * displacement / 0.003).reshape(n, -1),
                    (spring * twist / np.deg2rad(3)).reshape(n, -1),
                    (angles[:, :, 1:] * [1, np.sqrt(roll)]).reshape(n, -1),
                    np.sqrt(penalties),
                )
            )
            return np.concatenate(
                (local.ravel(), np.sqrt(smoothing) * np.diff(q, n=2, axis=0).ravel())
            )

        fit = least_squares(residual, seed.ravel().copy(), jac_sparsity=pattern)
        if not fit.success or not np.isfinite(fit.cost):
            raise ValueError(f"trajectory refit did not converge: {fit.message}")
        q = _freeze(fit.x.reshape(seed.shape))
        verdict = audit_refit(forward(q), frames, impact=impact)
        if verdict.wrist.frames != n:
            raise ValueError("forward model changed the frame count")
        return RefitRun(q, verdict, trail_scale, roll, smoothing)

    return GripStudy(
        frames,
        trail,
        solve(trail_stiffness, roll_weight, smoothing_weight),
        solve(0, roll_weight, smoothing_weight),
        solve(trail_stiffness, 1, smoothing_weight),
        solve(trail_stiffness, roll_weight, 0),
    )
