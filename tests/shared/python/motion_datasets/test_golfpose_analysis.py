"""Fitted-swing downstream analysis wiring (#16430).

Zero mocks: real ``GolfPoseSequenceV1`` contracts, real ``RetargetResult``
values, and the real analysis/biomechanics consumers behind the adapter.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_datasets.canonical import (
    LengthUnit,
    NativeFrameId,
    SwingEventsV1,
)
from src.shared.python.motion_datasets.golfpose_adapter import adapt_golfpose
from src.shared.python.motion_datasets.golfpose_analysis import (
    GolfPoseSwingAnalysisV1,
    analyze_fitted_golfpose,
)
from src.shared.python.motion_datasets.golfpose_contract import (
    N_KEYPOINTS,
    GolfPoseContractError,
    GolfPoseFrameV1,
    GolfPoseSequenceV1,
    GolfPoseTimebaseError,
    GolfPoseTimebaseV1,
    TimebaseMode,
)
from src.shared.python.motion_datasets.golfpose_fit import GolfPoseFitResult
from src.shared.python.motion_datasets.retarget import (
    RetargetResult,
    StageOneAlignment,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_FPS = 20.0
_FRAMES = 16
_SEGMENTS = ("left_hip", "left_shoulder", "left_wrist", "club_head")
_VERIFIED = GolfPoseTimebaseV1(mode="verified_pts", evidence="container PTS")


def _sequence(
    *, frames: int = _FRAMES, timebase: GolfPoseTimebaseV1 | None = None
) -> GolfPoseSequenceV1:
    times = np.arange(frames) / _FPS
    start, end = float(times[0]), float(times[-1])
    return GolfPoseSequenceV1(
        subject_id="P01",
        swing_id="S001",
        frames=tuple(
            GolfPoseFrameV1(index, time, np.zeros((N_KEYPOINTS, 3)))
            for index, time in enumerate(times)
        ),
        events=SwingEventsV1(
            address_s=start,
            top_s=start + 0.25 * (end - start),
            impact_s=start + 0.5 * (end - start),
            finish_s=end,
        ),
        native_frame=NativeFrameId.Z_UP_RH,
        native_length_unit=LengthUnit.METRE,
        timebase=GolfPoseTimebaseV1() if timebase is None else timebase,
    )


def _swing_site_positions(frames: int) -> np.ndarray:
    """Staggered speed pulses, integrated: distal segments peak later."""
    time_s = np.arange(frames) / _FPS
    positions = np.zeros((frames, len(_SEGMENTS), 3))
    for index in range(len(_SEGMENTS)):
        speed = (index + 1.0) * np.exp(-(((time_s - (0.2 + 0.12 * index)) / 0.08) ** 2))
        positions[:, index, 0] = np.cumsum(speed) / _FPS
    return positions


def _fit(
    sequence: GolfPoseSequenceV1,
    *,
    dataset_id: str | None = None,
    qpos: np.ndarray | None = None,
    positions: np.ndarray | None = None,
) -> GolfPoseFitResult:
    frames = len(sequence.frames)
    if qpos is None:
        qpos = np.zeros((frames, 2))
    if positions is None:
        positions = _swing_site_positions(frames)
    return GolfPoseFitResult(
        retarget=RetargetResult(
            keypoint_names=_SEGMENTS,
            qpos=np.asarray(qpos, dtype=float),
            target_positions_m=np.asarray(positions, dtype=float),
            site_positions_m=np.asarray(positions, dtype=float),
            weights=np.ones((frames, len(_SEGMENTS))),
            stage_one=StageOneAlignment(
                scale=1.0,
                root_pos_m=np.zeros(3),
                root_quat=np.array([1.0, 0.0, 0.0, 0.0]),
            ),
            trunk_coupling=None,
        ),
        excluded_keypoints=(),
        dataset_id=(
            adapt_golfpose(sequence).provenance.dataset_id
            if dataset_id is None
            else dataset_id
        ),
    )


def test_linear_joint_motion_has_exact_derivatives() -> None:
    sequence = _sequence(timebase=_VERIFIED)
    slope = np.array([0.5, -0.25])
    qpos = sequence.time_s[:, None] * slope
    result = analyze_fitted_golfpose(_fit(sequence, qpos=qpos), sequence)
    assert isinstance(result, GolfPoseSwingAnalysisV1)
    np.testing.assert_allclose(result.joint_velocity, np.tile(slope, (_FRAMES, 1)))
    np.testing.assert_allclose(result.joint_acceleration, 0.0, atol=1e-9)
    assert result.timebase_verified is True
    assert result.dataset_id == "nycu_golfpose:P01/S001"


def test_segment_speeds_feed_the_real_biomechanics_and_analysis_consumers() -> None:
    sequence = _sequence(timebase=_VERIFIED)
    result = analyze_fitted_golfpose(
        _fit(sequence), sequence, expected_segment_order=_SEGMENTS
    )
    assert tuple(result.segment_speeds_m_s) == _SEGMENTS
    profile = np.max(np.stack(list(result.segment_speeds_m_s.values())), axis=0)
    assert result.event_frames.peak == int(np.argmax(profile))
    assert result.timing.sequence_order == list(_SEGMENTS)
    assert result.timing.is_valid_sequence is True


@pytest.mark.parametrize(
    ("timebase", "match"),
    [
        (GolfPoseTimebaseV1(), "unverified"),
        (GolfPoseTimebaseV1(mode="nominal_fps", rate_hz=60.0), "nominal_fps"),
    ],
)
def test_non_authoritative_timebase_is_refused(
    timebase: GolfPoseTimebaseV1, match: str
) -> None:
    sequence = _sequence(timebase=timebase)
    with pytest.raises(GolfPoseTimebaseError, match=match):
        analyze_fitted_golfpose(_fit(sequence), sequence)


def test_override_keeps_the_unverified_label() -> None:
    sequence = _sequence()
    result = analyze_fitted_golfpose(
        _fit(sequence), sequence, allow_unverified_timebase=True
    )
    assert result.timebase_verified is False
    assert result.timebase_mode is TimebaseMode.UNVERIFIED


def test_fit_sequence_mismatch_fails_closed() -> None:
    sequence = _sequence(timebase=_VERIFIED)
    fit = _fit(sequence, dataset_id="nycu_golfpose:other/swing")
    with pytest.raises(GolfPoseContractError, match="dataset"):
        analyze_fitted_golfpose(fit, sequence)
    short = _fit(sequence, qpos=np.zeros((_FRAMES - 1, 2)))
    with pytest.raises(GolfPoseContractError, match="frames"):
        analyze_fitted_golfpose(short, sequence)


def test_too_few_frames_fails_closed() -> None:
    sequence = _sequence(frames=2, timebase=_VERIFIED)
    with pytest.raises(GolfPoseContractError, match="at least 3"):
        analyze_fitted_golfpose(_fit(sequence), sequence)


def test_unknown_expected_segment_fails_closed() -> None:
    sequence = _sequence(timebase=_VERIFIED)
    with pytest.raises(GolfPoseContractError, match="left_toe"):
        analyze_fitted_golfpose(
            _fit(sequence), sequence, expected_segment_order=("left_hip", "left_toe")
        )


def test_result_rejects_misshaped_and_non_finite_arrays() -> None:
    sequence = _sequence(timebase=_VERIFIED)
    good = analyze_fitted_golfpose(_fit(sequence), sequence)
    with pytest.raises(GolfPoseContractError, match="joint_velocity"):
        replace(good, joint_velocity=np.zeros(_FRAMES))
    bad_speeds = {name: value.copy() for name, value in good.segment_speeds_m_s.items()}
    bad_speeds[_SEGMENTS[0]][0] = np.nan
    with pytest.raises(GolfPoseContractError, match="finite"):
        replace(good, segment_speeds_m_s=bad_speeds)
