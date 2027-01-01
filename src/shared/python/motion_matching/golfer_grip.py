"""Multi-swing calibration on the existing anthropometric wrist chain (#18292)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .grip_fit import (
    Array,
    _finite_array,
    _matrices,
    _positive_finite_float,
    _validated_ranges,
    wrist_angles,
)


@dataclass(frozen=True)
class Swing:
    """Reconstructed world poses, before any bow or face correction. Club +y is shaft."""

    source: Literal["point", "video"]
    time_s: Array
    phase: tuple[str, ...]
    club: Array
    origin_m: Array
    forearm: Array  # proximal to roll
    wrist_m: Array

    def geometry(self) -> tuple[Array, Array]:
        """Audit inputs and return forearm-relative club and club-local wrist."""
        t = _finite_array(self.time_s, "time")
        if t.ndim != 1 or t.size < 3 or np.any(np.diff(t) <= 0):
            raise ValueError("time must contain at least three increasing seconds")
        if (
            self.source not in ("point", "video")
            or len(self.phase) != t.size
            or not all(self.phase)
        ):
            raise ValueError("expected point or video and a phase per frame")
        club, arm = _matrices(self.club), _matrices(self.forearm)
        wrist = _finite_array(self.wrist_m, "wrist")
        origin = _finite_array(self.origin_m, "origin")
        if (
            len(club) != t.size
            or arm.shape != club.shape
            or wrist.shape != origin.shape
            or wrist.shape != (t.size, 3)
        ):
            raise ValueError("pose and point lengths must match time")
        return arm.transpose(0, 2, 1) @ club, np.einsum(
            "nji,nj->ni", club, wrist - origin
        )


@dataclass(frozen=True)
class Report:
    """Model coordinates in roll, cock, flexion order. No measured wrist channels."""

    raw_deg: Array
    angles_deg: Array
    envelope: Array
    phase_distance_m: dict[str, tuple[float, float]]
    shaft_deg: Array
    max_error_m: float
    labels: tuple[str, ...]
    face_correction_deg: float


@dataclass(frozen=True)
class Grip:
    """Inferred hand orientation and wrist centre expressed in the club frame."""

    hand_in_club: Array
    offset_m: Array
    reports: tuple[Report, ...]
    wrist_base: Array
    limits: Array
    point_budget_m: float
    hand: Literal["lead", "trail"]
    provenance: str = "Grip, roll, face, pivot and per-hand loads inferred. Only net club wrench supported."

    def club_from_lead(self, hand: Array, wrist_m: Array) -> tuple[Array, Array]:
        """Drive the club from the lead wrist without imposing a face target."""
        if self.hand != "lead":
            raise ValueError("only the lead hand drives the club")
        club = _matrices(hand) @ self.hand_in_club.T
        wrist = _finite_array(wrist_m, "wrist")
        if wrist.shape != (len(club), 3):
            raise ValueError("expected one wrist point per hand pose")
        return club, wrist - club @ self.offset_m


def _usage(angles: Array, limits: Array) -> Array:
    """Unit ellipse for cock and flexion, independent axial hard stops."""
    scaled = angles / np.where(angles < 0, -limits[:, 0], limits[:, 1])
    return np.column_stack(
        (np.abs(scaled[:, 0]), np.linalg.norm(scaled[:, 1:], axis=1))
    )


def _report(
    s: Swing,
    relative: Array,
    local: Array,
    error: Array,
    base: Array,
    rotation: Array,
    limits: Array,
    face_rad: float,
) -> Report:
    raw = np.rad2deg(wrist_angles(s.forearm.transpose(0, 2, 1) @ s.club, base))
    angles = np.rad2deg(wrist_angles(relative @ rotation, base))
    usage = _usage(angles, limits)
    distance = np.linalg.norm(local, axis=1)
    spans = {}
    for phase in dict.fromkeys(s.phase):
        values = distance[np.asarray(s.phase) == phase]
        spans[phase] = float(values.min()), float(values.max())
    shaft = np.rad2deg(np.arccos(np.clip(relative[:, 2, 1], -1, 1)))
    labels = tuple(
        "limit-determined" if peak >= 0.99 else "prior-dominated"
        for peak in usage.max(axis=0)[[0, 1, 1]]
    )
    return Report(
        raw,
        angles,
        usage.max(axis=1),
        spans,
        shaft,
        float(error.max()),
        labels,
        float(np.degrees(face_rad)),
    )


def _face_offsets(centres: Array, budget: float) -> Array:
    """Infer a constant face bias per swing from off-axis wrist centres."""

    def residual(yaw: Array) -> Array:
        turns = Rotation.from_euler("y", yaw[:, None]).as_matrix()
        points = np.einsum("nji,nj->ni", turns, centres)
        return np.concatenate(
            ((points - points.mean(axis=0)).ravel() / budget, 0.1 * yaw)
        )

    fit = least_squares(residual, np.zeros(len(centres)))
    if not fit.success:
        raise ValueError("face calibration did not converge")
    return np.asarray(fit.x)


def fit_golfer_grip(
    swings: Sequence[Swing],
    wrist_base: Array,
    ranges_deg: Array,
    *,
    point_budget_m: float,
    hand: Literal["lead", "trail"] = "lead",
) -> Grip:
    """Fit one rigid transform per golfer and hand. Fail closed on any hard stop."""
    budget = _positive_finite_float(point_budget_m, "point_budget_m")
    limits = _validated_ranges(ranges_deg)
    if limits.shape != (3, 2) or np.any(limits[:, 0] >= 0) or np.any(limits[:, 1] <= 0):
        raise ValueError("three coordinate ranges must straddle neutral")
    if len(swings) < 2:
        raise ValueError("need multiple swings")
    geometry = [s.geometry() for s in swings]
    if hand not in ("lead", "trail"):
        raise ValueError("expected lead or trail hand")
    face: Array = np.zeros(len(swings))
    if hand == "lead":
        centres = np.stack([local.mean(axis=0) for _, local in geometry])
        face = _face_offsets(centres, budget)
        turns = Rotation.from_euler("y", face[:, None]).as_matrix()
        geometry = [
            (r @ turn, local @ turn)
            for (r, local), turn in zip(geometry, turns, strict=True)
        ]
    offset = np.mean([local.mean(axis=0) for _, local in geometry], axis=0)
    errors = [np.linalg.norm(local - offset, axis=1) for _, local in geometry]
    if any(np.max(err) > budget for err in errors):
        raise ValueError("wrist-to-grip error exceeds point budget")
    stack = np.concatenate([r for r, _ in geometry])
    cuts = np.cumsum([len(s.time_s) for s in swings])[:-1]
    steps = [np.diff(s.time_s) for s in swings]

    def residual(vector: Array) -> Array:
        rotation = Rotation.from_rotvec(vector).as_matrix()
        angles = np.rad2deg(wrist_angles(stack @ rotation, wrist_base))
        # Weak shaft twist prior in the supplied club frame, no impact target.
        terms = [vector * np.array([0.02, 0.005, 0.02])]
        for part, dt in zip(np.split(angles, cuts), steps, strict=True):
            usage = _usage(part, limits)
            velocity = np.diff(part[:, 0]) / dt
            terms.extend(
                [
                    (50 * np.maximum(usage - 0.995, 0)).ravel() / np.sqrt(len(part)),
                    usage.ravel() / np.sqrt(len(part)),
                    np.diff(velocity) / (360 * np.sqrt(len(part))),
                ]
            )
        return np.concatenate(terms)

    candidates = []
    for start in np.vstack((np.zeros(3), np.eye(3), -np.eye(3))):
        trial = least_squares(residual, start * np.pi / 2, max_nfev=120)
        if not trial.success:
            continue
        rotation = Rotation.from_rotvec(trial.x).as_matrix()
        angles = np.rad2deg(wrist_angles(stack @ rotation, wrist_base))
        if np.all(_usage(angles, limits) <= 1):
            candidates.append((trial.cost, rotation))
    if not candidates:
        raise ValueError("no feasible common grip found within coupled wrist stops")
    _, rotation = min(candidates, key=lambda item: item[0])
    reports = tuple(
        _report(s, r, local, error, wrist_base, rotation, limits, yaw)
        for s, (r, local), error, yaw in zip(
            swings, geometry, errors, face, strict=True
        )
    )
    return Grip(
        rotation, offset, reports, wrist_base.copy(), limits.copy(), budget, hand
    )


def select_trail_pivot(
    grip: Grip,
    held_out: Sequence[tuple[Swing, Array, Array]],
    *,
    bound_deg: float,
) -> bool:
    """Gate a predeclared shaft-axis pivot on independent marked hand rotations.

    Each tuple contains an unseen swing, measured hand frames and proposed
    pivot degrees per frame. The caller partitions by swing before fitting.
    """
    if grip.hand != "trail":
        raise ValueError("pivot requires a trail grip")
    bound = _positive_finite_float(bound_deg, "bound_deg")
    for swing, marked, proposal in held_out:
        relative, local = swing.geometry()
        reference = _matrices(marked)
        pivot = _finite_array(proposal, "pivot")
        if reference.shape != relative.shape or pivot.shape != (len(relative),):
            raise ValueError("expected a marked pose and pivot per frame")
        if np.any(np.abs(pivot) > bound):
            return False
        turn = Rotation.from_euler("y", pivot[:, None], degrees=True).as_matrix()
        error = np.linalg.norm(local - turn @ grip.offset_m, axis=1)
        if np.any(error > grip.point_budget_m):
            return False
        candidate = turn @ grip.hand_in_club
        angles = np.rad2deg(wrist_angles(relative @ candidate, grip.wrist_base))
        if np.any(_usage(angles, grip.limits) > 1):
            return False
        observed = swing.club.transpose(0, 2, 1) @ reference
        rigid_error = np.linalg.norm(observed - grip.hand_in_club)
        if np.linalg.norm(observed - candidate) >= rigid_error:
            return False
    return bool(held_out)
