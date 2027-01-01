"""Mismatched-model synthetic swing and wrist identifiability report (#18294).

Synthetic data only. Frames and method are stated in
docs/motion_pipeline/wrist_identifiability.md (frame audit: #18293).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares, linprog
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles.wrist_rom import hard_limits_rad
from src.shared.python.core.contracts import require
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.estimation.identifiability import finite_difference_jacobian
from src.shared.python.estimation.synthetic_ground_truth import (
    SyntheticCamera,
    project_world_point,
)
from src.shared.python.motion_pipeline import CameraExtrinsics, CameraIntrinsics

Array = NDArray[np.float64]
SIDES = ("lead", "trail")
JOINTS = ("flex", "dev", "pro", "grip_roll")
CHANNELS = tuple(f"{side}_{joint}" for side in SIDES for joint in JOINTS)
LABELS = ("measured", "prior-dominated", "limit-determined")
_ROLL_LIMIT = np.deg2rad(30.0)
_PRIOR_STD = np.tile(np.deg2rad([20.0, 10.0, 30.0, 10.0]), 2)
_LOWER = np.tile(np.append(hard_limits_rad()[0], -_ROLL_LIMIT), 2)
_UPPER = np.tile(np.append(hard_limits_rad()[1], _ROLL_LIMIT), 2)
_OFFSET_STD_M = 0.015  # prior on each wrist-to-grip offset component
_PIXEL_STD, _CLOSE_M, _CLOSE_RAD = 2.0, 0.005, np.deg2rad(3.0)
_SHAFT = np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)
_HAND_M, _CLUB_M, _TOE_M = 0.08, 1.1, 0.1
_GRIP_M = (0.10, 0.18)  # butt to lead and trail grip points


@dataclass(frozen=True)
class SyntheticSwing:
    """Truth angles (N,8), observed pixels and the nominal inputs of the fit."""

    angles: Array
    pixels: Array  # (N, cameras, points, 2)
    elbows: Array  # (N, 2, 3), as observed
    wrists: Array  # (N, 2, 3), as observed
    forearms: Array  # (N, 2, 3, 3), roll reference from the forearm frame
    styloids: bool


def ar1_noise(
    rng: np.random.Generator, shape: tuple[int, ...], sigma: float, rho: float
) -> Array:
    """Stationary AR(1) noise along the first axis."""
    require(0.0 <= rho < 1.0 and sigma >= 0.0, "need sigma >= 0 and 0 <= rho < 1")
    out = rng.normal(0.0, sigma, shape)
    for k in range(1, shape[0]):
        out[k] = rho * out[k - 1] + np.sqrt(1.0 - rho**2) * out[k]
    return out


def _cameras(focal: float = 1400.0, yaw_error: float = 0.0) -> list[SyntheticCamera]:
    """Two nominally orthogonal pinhole views, 4 m from the hands."""
    cameras = []
    for index, azimuth in enumerate((0.0, np.pi / 2)):
        base = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        turn = Rotation.from_euler("z", azimuth + yaw_error).as_matrix()
        cameras.append(
            SyntheticCamera(
                f"cam{index}",
                CameraIntrinsics(fx=focal, fy=focal, cx=960.0, cy=540.0),
                CameraExtrinsics(
                    rotation=(base @ turn).tolist(), translation=[0.0, 1.0, 4.0]
                ),
            )
        )
    return cameras


def _hand(forearm: Array, angles: Array, side: int) -> Array:
    flex, dev, pro = angles
    pro, dev = (-pro, dev) if side == 0 else (pro, -dev)
    return forearm @ Rotation.from_euler("YZX", [pro, flex, dev]).as_matrix()


def _chain(
    state: Array,
    forearm: Array,
    wrist: Array,
    side: int,
    hand_m: float = _HAND_M,
    offset: Array | float = 0.0,
) -> tuple[Array, Array, Array]:
    """Return hand frame, club frame and (butt, head, toe) from one arm."""
    hand = _hand(forearm, state[:3], side)
    club = hand @ Rotation.from_rotvec(state[3] * _SHAFT).as_matrix()
    shaft = hand @ _SHAFT
    grip = wrist + hand @ (np.array([0.0, -hand_m, 0.0]) + offset)
    butt = grip - _GRIP_M[side] * shaft
    head = butt + _CLUB_M * shaft
    return hand, club, np.array([butt, head, head + _TOE_M * club[:, 0]])


def _points(
    swing_elbow: Array, wrist: Array, hand: Array, club_points: Array, styloids: bool
) -> Array:
    """Observed landmarks: elbows, wrists, club and optional radial styloids."""
    extra = wrist + 0.04 * hand[:, :, 0] if styloids else np.empty((0, 3))
    return np.vstack([swing_elbow, wrist, club_points, extra])


def _project(points: Array, cameras: list[SyntheticCamera]) -> Array:
    return np.array([[project_world_point(c, p)[:2] for p in points] for c in cameras])


def generate_truth(
    n_frames: int = 20,
    seed: int = 0,
    *,
    mismatch: bool = True,
    styloids: bool = False,
) -> SyntheticSwing:
    """Simulate a short closed-chain swing; ``mismatch=False`` is noiseless."""
    require(n_frames >= 2, "n_frames must be >= 2")
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_frames)
    scale = 1.0 if mismatch else 0.0
    command = np.deg2rad([[20, -10, 15, 5], [25, 5, -10, -5]]) * np.sin(
        np.pi * (t[:, None, None] + 0.25)
    )
    # Compliant wrist: flexion deflects under an assumed load over stiffness.
    load = 3.0 * np.sin(np.pi * t)  # N m
    command[:, :, 0] += scale * (load / 25.0)[:, None]  # N m/rad
    hand_m = _HAND_M * (1.0 + 0.06 * scale)
    elbows, wrists, forearms, shown = [], [], [], []
    for k in range(n_frames):
        lead_forearm = Rotation.from_euler(
            "xz", [50 + 60 * t[k], -20 + 40 * t[k]], degrees=True
        ).as_matrix()
        lead_wrist = np.array([0.1 * t[k], -0.25, 0.9 + 0.2 * t[k]])
        lead_hand, club, points = _chain(
            command[k, 0], lead_forearm, lead_wrist, 0, hand_m
        )
        # Solve the trail forearm so the truth chain closes on the same club.
        give = Rotation.from_rotvec(scale * np.deg2rad([1.5, -1.0, 1.0])).as_matrix()
        roll = Rotation.from_rotvec(command[k, 1, 3] * _SHAFT).as_matrix()
        trail_hand = give @ club @ roll.T
        local = _hand(np.eye(3), command[k, 1, :3], 1)
        trail_forearm = trail_hand @ local.T
        grip = points[0] + _GRIP_M[1] * (trail_hand @ _SHAFT)
        trail_wrist = grip + hand_m * trail_hand[:, 1]
        wrist = np.array([lead_wrist, trail_wrist])
        frames = np.array([lead_forearm, trail_forearm])
        length = 0.26 * (1.0 + 0.04 * scale)
        elbow = wrist + length * frames[:, :, 1]
        hands = np.array([lead_hand, trail_hand])
        elbows.append(elbow)
        wrists.append(wrist)
        forearms.append(frames)
        shown.append(_points(elbow, wrist, hands, points, styloids))
    cameras = _cameras(1400.0 * (1 + 0.005 * scale), np.deg2rad(0.4) * scale)
    pixels = np.array([_project(p, cameras) for p in shown])
    if mismatch:
        velocity = np.gradient(pixels, axis=0)
        exposure = rng.uniform(0.0, 0.2, (n_frames, 2, 1, 1))  # frame fraction
        pixels = pixels + exposure * velocity
        pixels += ar1_noise(rng, pixels.shape, sigma=_PIXEL_STD, rho=0.8)
    jitter = ar1_noise(rng, (n_frames, 2, 3), 0.004 * scale, 0.8)
    return SyntheticSwing(
        angles=command.reshape(n_frames, 8),
        pixels=pixels,
        elbows=np.array(elbows) + jitter,
        wrists=np.array(wrists) - jitter,
        forearms=np.array(forearms),
        styloids=styloids,
    )


def residual(state: Array, swing: SyntheticSwing, k: int) -> Array:
    """Whitened data residual: pixels from the lead chain, then grip closure.

    ``state`` holds 8 angles, optionally followed by two 3-vector grip offsets.
    """
    offsets = state[8:].reshape(2, 3) if state.size > 8 else np.zeros((2, 3))
    chains = [
        _chain(
            state[4 * s : 4 * s + 4],
            swing.forearms[k, s],
            swing.wrists[k, s],
            s,
            offset=offsets[s],
        )
        for s in (0, 1)
    ]
    hands = np.array([c[0] for c in chains])
    points = _points(
        swing.elbows[k], swing.wrists[k], hands, chains[0][2], swing.styloids
    )
    pixel = (_project(points, _cameras()) - swing.pixels[k]) / _PIXEL_STD
    gap = (chains[1][2][0] - chains[0][2][0]) / _CLOSE_M
    turn = Rotation.from_matrix(chains[1][1] @ chains[0][1].T).as_rotvec()
    return np.concatenate([pixel.ravel(), gap, turn / _CLOSE_RAD])


def classify(
    *, data_std: float, prior_std: float, limit_std: float, at_limit: bool
) -> str:
    """Label one channel from what bounds it: data, prior or joint limit."""
    if at_limit:
        return "limit-determined"
    if data_std < prior_std and data_std < limit_std:
        return "measured"
    return "limit-determined" if limit_std < prior_std else "prior-dominated"


@dataclass(frozen=True)
class Channel:
    """One wrist channel aggregated over frames (angles in degrees)."""

    name: str
    label: str
    data_std_deg: float
    posterior_std_deg: float
    rmse_deg: float


@dataclass(frozen=True)
class LoadAmbiguity:
    """Spread of each hand's load over all splits that give one net wrench."""

    nullity: int
    intervals: dict[str, tuple[float, float]] = field(
        default_factory=dict, kw_only=True
    )
    half_range: dict[str, float]  # N for forces, N m for torques


def hand_load_ambiguity(
    lead: Array,
    trail: Array,
    wrench: Array,
    max_force: float = 600.0,
    max_torque: float = 30.0,
) -> LoadAmbiguity:
    """Bound each per-hand load component for a net wrench about the origin."""
    grasp = np.zeros((6, 12))
    for hand, point in enumerate((lead, trail)):
        x, y, z = point
        col = 6 * hand
        grasp[:3, col : col + 3] = np.eye(3)
        grasp[3:, col : col + 3] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
        grasp[3:, col + 3 : col + 6] = np.eye(3)
    caps = ([max_force] * 3 + [max_torque] * 3) * 2
    names = [f"{s}_{a}" for s in SIDES for a in ("fx", "fy", "fz", "tx", "ty", "tz")]
    intervals = {}
    half = {}
    for i, name in enumerate(names):
        ends = []
        for sign in (1.0, -1.0):
            cost = np.zeros(12)
            cost[i] = sign
            solved = linprog(
                cost, A_eq=grasp, b_eq=wrench, bounds=[(-c, c) for c in caps]
            )
            require(solved.success, "wrench exceeds the assumed hand capacity")
            ends.append(float(np.asarray(solved.x)[i]))  # = sign * solved.fun
        intervals[name] = (ends[0], ends[1])
        half[name] = float((ends[1] - ends[0]) / 2.0)
    return LoadAmbiguity(
        12 - int(np.linalg.matrix_rank(grasp)), half, intervals=intervals
    )


@dataclass(frozen=True)
class Report:
    """Channel labels, kinematic null-space size and per-hand load ambiguity."""

    channels: tuple[Channel, ...]
    kinematic_nullity: int
    load: LoadAmbiguity
    frames: int
    styloids: bool

    def to_markdown(self) -> str:
        """Render the report; all figures come from synthetic data."""
        rows = [
            f"| {c.name} | {c.label} | {c.data_std_deg:.1f} | "
            f"{c.posterior_std_deg:.1f} | {c.rmse_deg:.1f} |"
            for c in self.channels
        ]
        half = self.load.half_range
        load = ", ".join(f"{k} {v:.0f}" for k, v in half.items())
        head = (
            f"# Synthetic, {self.frames} frames, styloids: {self.styloids}\n"
            "Frames: forearm +Y proximal, intrinsic YZX, lead = left.\n"
            f"Kinematic null directions: {self.kinematic_nullity}\n\n"
            "| Channel | Label | Data std | Posterior std | RMSE |\n"
            "| --- | --- | --- | --- | --- |\n"
        )
        tail = f"\n\nLoad null space: {self.load.nullity}. Half-range (N, Nm): {load}\n"
        return head + "\n".join(rows) + tail


def _frame(swing: SyntheticSwing, k: int) -> tuple[Array, Array, Array, int]:
    """MAP fit of one frame: estimate, data std, posterior std and nullity."""

    prior = np.append(_PRIOR_STD, np.full(6, _OFFSET_STD_M))
    lower = np.append(_LOWER, np.full(6, -0.05))
    upper = np.append(_UPPER, np.full(6, 0.05))

    def stacked(x: Array) -> Array:
        return np.concatenate([residual(x, swing, k), x / prior])

    fit = least_squares(stacked, np.zeros(14), bounds=(lower, upper))
    jac = finite_difference_jacobian(lambda x: residual(x, swing, k), fit.x)
    _, sigma, vt = np.linalg.svd(jac, full_matrices=False)
    keep = sigma > 1e-6 * sigma[0]
    covariance = (vt[keep].T / sigma[keep] ** 2) @ vt[keep]
    in_null = np.linalg.norm(vt[~keep], axis=0) > 1e-3
    data_std = np.where(in_null, np.inf, np.sqrt(np.diag(covariance)))
    posterior = np.linalg.inv(jac.T @ jac + np.diag(prior**-2.0))
    std = np.sqrt(np.diag(posterior))
    return fit.x[:8], data_std[:8], std[:8], int((~keep).sum())


def _wrench(swing: SyntheticSwing) -> tuple[Array, Array, Array]:
    """Grip points about the club centre and a mid-swing net wrench."""
    ends = [
        _chain(swing.angles[k, :4], swing.forearms[k, 0], swing.wrists[k, 0], 0)[2][:2]
        for k in range(len(swing.angles))
    ]
    path = np.mean(ends, axis=1)
    mid, dt = len(path) // 2, 0.3 / (len(path) - 1)  # assumed 0.3 s downswing
    accel = np.gradient(np.gradient(path, dt, axis=0), dt, axis=0)[mid]
    force = 0.31 * (accel + np.array([0.0, 0.0, GRAVITY_M_S2]))  # 0.31 kg club
    axis = (ends[mid][1] - ends[mid][0]) / _CLUB_M
    lead, trail = ((d - _CLUB_M / 2.0) * axis for d in _GRIP_M)
    return lead, trail, np.concatenate([force, np.zeros(3)])


def build_report(swing: SyntheticSwing) -> Report:
    """Fit each frame with the nominal model and label every channel."""
    fits = [_frame(swing, k) for k in range(len(swing.angles))]
    estimate, data_std, posterior = (np.array([f[i] for f in fits]) for i in range(3))
    limit_std = (_UPPER - _LOWER) / np.sqrt(12.0)
    at_limit = np.minimum(estimate - _LOWER, _UPPER - estimate) < np.deg2rad(0.5)
    channels = []
    for i, name in enumerate(CHANNELS):
        labels = [
            classify(
                data_std=data_std[k, i],
                prior_std=_PRIOR_STD[i],
                limit_std=limit_std[i],
                at_limit=bool(at_limit[k, i]),
            )
            for k in range(len(fits))
        ]
        # Conservative: one weak frame demotes the channel.
        label = max(labels, key=LABELS.index)
        error = estimate[:, i] - swing.angles[:, i]
        channels.append(
            Channel(
                name,
                label,
                float(np.rad2deg(data_std[:, i].max())),
                float(np.rad2deg(posterior[:, i].max())),
                float(np.rad2deg(np.sqrt(np.mean(error**2)))),
            )
        )
    return Report(
        tuple(channels),
        max(f[3] for f in fits),
        hand_load_ambiguity(*_wrench(swing)),
        len(fits),
        swing.styloids,
    )


if __name__ == "__main__":
    for marked in (False, True):
        report = build_report(generate_truth(styloids=marked))
        sys.stdout.write(report.to_markdown())
