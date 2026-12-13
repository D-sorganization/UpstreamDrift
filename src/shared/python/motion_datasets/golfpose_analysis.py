"""Wire a fitted GolfPose swing into downstream kinematics, biomechanics and analysis.

Part of the NYCU GolfPose integration (#16430). The fitted trajectory from
:mod:`golfpose_fit` is only meaningful downstream when its clock authority is
carried along: joint derivatives use the sequence's own timestamps, the
kinematic-sequence and swing-event consumers receive the same labelled
timebase, and nothing here upgrades an unverified clock to an exact one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from src.shared.python.analysis.swing_events import (
    SwingEventFrames,
    detect_swing_events,
)
from src.shared.python.biomechanics.kinematic_sequence import (
    SegmentTimingAnalyzer,
    SegmentTimingResult,
)
from src.shared.python.motion_datasets.golfpose_adapter import adapt_golfpose
from src.shared.python.motion_datasets.golfpose_consumer import (
    require_timebase_authority,
)
from src.shared.python.motion_datasets.golfpose_contract import (
    GolfPoseContractError,
    GolfPoseSequenceV1,
    TimebaseMode,
)
from src.shared.python.motion_datasets.golfpose_fit import GolfPoseFitResult

__all__ = ["GolfPoseSwingAnalysisV1", "analyze_fitted_golfpose"]

_MIN_FRAMES = 3


@dataclass(frozen=True, eq=False)
class GolfPoseSwingAnalysisV1:
    """Downstream derivatives, segment timing and event frames for a fitted swing.

    ``timebase_mode`` is the source sequence's declared clock authority; it is
    never upgraded here, so callers can see whether the derivatives rest on
    verified timestamps or on an explicitly accepted clock.
    """

    joint_velocity: np.ndarray
    joint_acceleration: np.ndarray
    segment_speeds_m_s: Mapping[str, np.ndarray]
    event_frames: SwingEventFrames
    timing: SegmentTimingResult
    timebase_mode: TimebaseMode
    dataset_id: str

    def __post_init__(self) -> None:
        velocity = np.asarray(self.joint_velocity, dtype=np.float64)
        acceleration = np.asarray(self.joint_acceleration, dtype=np.float64)
        if (
            velocity.ndim != 2
            or velocity.shape != acceleration.shape
            or not np.all(np.isfinite(velocity))
            or not np.all(np.isfinite(acceleration))
        ):
            raise GolfPoseContractError(
                "joint_velocity: expected finite matching (frames, nq) arrays, got "
                f"{velocity.shape} and {acceleration.shape}"
            )
        speeds = {
            name: np.asarray(value, dtype=np.float64)
            for name, value in self.segment_speeds_m_s.items()
        }
        if not speeds or any(
            speed.shape != (velocity.shape[0],) for speed in speeds.values()
        ):
            raise GolfPoseContractError(
                f"segment_speeds_m_s: every segment needs ({velocity.shape[0]},)"
            )
        if not all(np.all(np.isfinite(speed)) for speed in speeds.values()):
            raise GolfPoseContractError("segment_speeds_m_s: values must be finite")
        if not isinstance(self.event_frames, SwingEventFrames):
            raise GolfPoseContractError("event_frames must be a SwingEventFrames")
        if not isinstance(self.timing, SegmentTimingResult):
            raise GolfPoseContractError("timing must be a SegmentTimingResult")
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise GolfPoseContractError("dataset_id must be a non-empty string")
        object.__setattr__(self, "joint_velocity", velocity)
        object.__setattr__(self, "joint_acceleration", acceleration)
        object.__setattr__(self, "segment_speeds_m_s", speeds)
        object.__setattr__(self, "timebase_mode", TimebaseMode(self.timebase_mode))

    @property
    def timebase_verified(self) -> bool:
        """True only when the source timestamps had verified clock authority."""
        return self.timebase_mode is TimebaseMode.VERIFIED_PTS


def analyze_fitted_golfpose(
    fit: GolfPoseFitResult,
    sequence: GolfPoseSequenceV1,
    *,
    expected_segment_order: Sequence[str] | None = None,
    allow_unverified_timebase: bool = False,
) -> GolfPoseSwingAnalysisV1:
    """Wire ``fit`` into the kinematics, biomechanics and analysis consumers.

    Preconditions: ``fit`` was produced from ``sequence`` (same adapted
    ``dataset_id`` and one qpos row per frame); ``sequence`` has at least
    three frames; its timebase is verified, or the caller explicitly accepts
    a non-authoritative clock; ``expected_segment_order`` names only fitted
    segments.
    Postconditions: finite ``(T, nq)`` joint velocity/acceleration from the
    sequence timestamps, one non-negative speed per fitted segment, ordered
    swing event frames and a kinematic-sequence result labelled with the
    source timebase -- an unverified clock is never reported as exact.
    """
    if not isinstance(fit, GolfPoseFitResult):
        raise GolfPoseContractError("fit must be a GolfPoseFitResult")
    if not isinstance(sequence, GolfPoseSequenceV1):
        raise GolfPoseContractError("sequence must be a GolfPoseSequenceV1")
    time_s = sequence.time_s
    if time_s.size < _MIN_FRAMES:
        raise GolfPoseContractError(
            f"sequence needs at least {_MIN_FRAMES} frames for swing analysis, "
            f"got {time_s.size}"
        )
    require_timebase_authority(sequence, allow_unverified_timebase)
    dataset_id = adapt_golfpose(sequence).provenance.dataset_id
    if fit.dataset_id != dataset_id:
        raise GolfPoseContractError(
            f"fit dataset_id {fit.dataset_id!r} does not match sequence {dataset_id!r}"
        )
    qpos = np.asarray(fit.retarget.qpos, dtype=np.float64)
    if qpos.shape[0] != time_s.size:
        raise GolfPoseContractError(
            f"qpos frames {qpos.shape[0]} do not match sequence frames {time_s.size}"
        )
    names = fit.retarget.keypoint_names
    positions = np.asarray(fit.retarget.site_positions_m, dtype=np.float64)
    if positions.shape[:2] != (time_s.size, len(names)):
        raise GolfPoseContractError(
            "site_positions_m: expected "
            f"{(time_s.size, len(names), 3)}, got {positions.shape}"
        )
    if expected_segment_order is not None:
        unknown = sorted(set(expected_segment_order) - set(names))
        if unknown:
            raise GolfPoseContractError(
                f"expected_segment_order names unfitted segment(s) {unknown}"
            )

    joint_velocity = np.gradient(qpos, time_s, axis=0)
    joint_acceleration = np.gradient(joint_velocity, time_s, axis=0)
    segment_speeds = {
        name: np.linalg.norm(np.gradient(positions[:, index], time_s, axis=0), axis=1)
        for index, name in enumerate(names)
    }
    profile = np.max(np.stack(list(segment_speeds.values())), axis=0)
    fps = 1.0 / float(np.median(np.diff(time_s)))
    return GolfPoseSwingAnalysisV1(
        joint_velocity=joint_velocity,
        joint_acceleration=joint_acceleration,
        segment_speeds_m_s=segment_speeds,
        event_frames=detect_swing_events(profile, fps),
        timing=SegmentTimingAnalyzer(
            expected_order=(
                None if expected_segment_order is None else list(expected_segment_order)
            )
        ).analyze(dict(segment_speeds), time_s),
        timebase_mode=sequence.timebase.mode,
        dataset_id=dataset_id,
    )
