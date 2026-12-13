"""Downstream kinematics consumer wiring for NYCU GolfPose (#16430).

Two fail-closed gates sit between a local GolfPose payload and any
downstream kinematics:

* the legal hold -- ``golfpose_nycu_local`` is permission-only, so the
  default registry refuses to resolve it before a file is read;
* timebase honesty -- an unverified or nominal clock never becomes an
  exact velocity claim.

Kinematics are computed only from verified timestamps unless the caller
explicitly accepts a non-authoritative clock, and the result keeps that
distinction labelled rather than silently erasing it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from src.shared.python.dataset_tools.registry import (
    GOLFPOSE_NYCU_DATASET_ID,
    DatasetRegistry,
    LocalOnlyError,
    build_default_registry,
)
from src.shared.python.motion_datasets.golfpose_adapter import adapt_golfpose
from src.shared.python.motion_datasets.golfpose_contract import (
    GolfPoseContractError,
    GolfPoseSequenceV1,
    GolfPoseTimebaseError,
    TimebaseMode,
)

__all__ = [
    "GOLFPOSE_NYCU_DATASET_ID",
    "GolfPoseKinematicsV1",
    "keypoint_kinematics",
    "load_golfpose_sequence",
    "require_timebase_authority",
    "resolve_golfpose_local_root",
]


def resolve_golfpose_local_root(
    registry: DatasetRegistry | None = None,
) -> Path:
    """Resolve the governed GolfPose root, enforcing the legal hold.

    Preconditions: none; ``registry`` defaults to the repository registry.
    Postconditions: returns the local NYCU GolfPose root. A held dataset
    (the current permission-only state) raises :class:`HeldDatasetError`
    before any payload is touched.
    """
    active = build_default_registry() if registry is None else registry
    return active.resolve(GOLFPOSE_NYCU_DATASET_ID)


def require_timebase_authority(
    sequence: GolfPoseSequenceV1, allow_unverified_timebase: bool
) -> None:
    """Refuse a non-authoritative clock unless the caller explicitly accepts it.

    Preconditions: ``sequence`` is a validated :class:`GolfPoseSequenceV1`.
    Postconditions: returns for a verified timebase or when
    ``allow_unverified_timebase`` is True (the caller keeps the label);
    otherwise raises :class:`GolfPoseTimebaseError` naming the declared mode.
    """
    mode = sequence.timebase.mode
    if mode is TimebaseMode.VERIFIED_PTS or allow_unverified_timebase:
        return
    raise GolfPoseTimebaseError(
        f"timebase {mode.value!r} is not authoritative for kinematics; "
        "provide verified_pts evidence or pass allow_unverified_timebase=True"
    )


def load_golfpose_sequence(
    path: str | Path,
    *,
    registry: DatasetRegistry | None = None,
    allow_unverified_timebase: bool = False,
) -> GolfPoseSequenceV1:
    """Load one ``golfpose_v1`` document from the governed local root.

    Preconditions: ``path`` lies inside the root resolved for
    ``golfpose_nycu_local``; the legal hold is checked before the path is
    read. Postconditions: the returned sequence has a verified timebase,
    unless ``allow_unverified_timebase`` is True, in which case the
    document's declared timebase is preserved unchanged.
    """
    root = resolve_golfpose_local_root(registry).resolve()
    target = Path(path).expanduser().resolve()
    if target != root and root not in target.parents:
        raise LocalOnlyError(
            f"GolfPose payload {target} is outside the governed root {root}"
        )
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise GolfPoseContractError("payload: expected a mapping")
    sequence = GolfPoseSequenceV1.from_dict(payload)
    require_timebase_authority(sequence, allow_unverified_timebase)
    return sequence


@dataclass(frozen=True, eq=False)
class GolfPoseKinematicsV1:
    """Finite-difference keypoint kinematics with their timing authority."""

    velocity_m_s: np.ndarray
    speed_m_s: np.ndarray
    timebase_mode: TimebaseMode
    dataset_id: str

    @property
    def timebase_verified(self) -> bool:
        """True only when the source timestamps had verified clock authority."""
        return self.timebase_mode is TimebaseMode.VERIFIED_PTS

    def __post_init__(self) -> None:
        velocity = np.asarray(self.velocity_m_s, dtype=np.float64)
        speed = np.asarray(self.speed_m_s, dtype=np.float64)
        if velocity.ndim != 3 or velocity.shape[2] != 3:
            raise GolfPoseContractError(
                f"velocity_m_s: expected (frames, keypoints, 3), got {velocity.shape}"
            )
        if speed.shape != velocity.shape[:2]:
            raise GolfPoseContractError(
                f"speed_m_s: shape {speed.shape} != {velocity.shape[:2]}"
            )
        if not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(speed)):
            raise GolfPoseContractError("kinematics: values must be finite")
        object.__setattr__(self, "velocity_m_s", velocity)
        object.__setattr__(self, "speed_m_s", speed)
        object.__setattr__(self, "timebase_mode", TimebaseMode(self.timebase_mode))


def keypoint_kinematics(
    sequence: GolfPoseSequenceV1,
    *,
    allow_unverified_timebase: bool = False,
) -> GolfPoseKinematicsV1:
    """Compute finite-difference keypoint velocity for ``sequence``.

    Preconditions: the timebase is verified, or
    ``allow_unverified_timebase`` explicitly accepts a non-authoritative
    clock. Postconditions: ``(frames, 22, 3)`` velocities in m/s on the
    canonical Z-up frame plus per-keypoint speed; ``timebase_verified``
    reports the source clock authority without erasing it.
    """
    require_timebase_authority(sequence, allow_unverified_timebase)
    trajectory = adapt_golfpose(sequence)
    time_s = trajectory.keypoints.time_s
    velocity = np.asarray(
        np.gradient(trajectory.keypoints.positions_m, time_s, axis=0),
        dtype=np.float64,
    )
    return GolfPoseKinematicsV1(
        velocity_m_s=velocity,
        speed_m_s=np.linalg.norm(velocity, axis=2),
        timebase_mode=sequence.timebase.mode,
        dataset_id=trajectory.provenance.dataset_id,
    )
