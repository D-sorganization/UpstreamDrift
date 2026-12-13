"""GolfPose downstream kinematics consumer gates (#16430 PR 3).

Zero mocks: real environment variables, real registry, real files on disk.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.dataset_tools.registry import (
    DatasetRegistry,
    DatasetSpec,
    HeldDatasetError,
    LocalOnlyError,
)
from src.shared.python.motion_datasets.canonical import (
    LengthUnit,
    NativeFrameId,
    SwingEventsV1,
)
from src.shared.python.motion_datasets.golfpose_consumer import (
    GOLFPOSE_NYCU_DATASET_ID,
    GolfPoseKinematicsV1,
    keypoint_kinematics,
    load_golfpose_sequence,
    resolve_golfpose_local_root,
)
from src.shared.python.motion_datasets.golfpose_contract import (
    N_KEYPOINTS,
    GolfPoseFrameV1,
    GolfPoseSequenceV1,
    GolfPoseTimebaseError,
    GolfPoseTimebaseV1,
    TimebaseMode,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_ENV = "GOLFPOSE_TEST_ROOT"
_VERIFIED = GolfPoseTimebaseV1(mode="verified_pts", evidence="container PTS")


@contextmanager
def _env_root(root: Path) -> Iterator[None]:
    previous = os.environ.get(_ENV)
    os.environ[_ENV] = str(root)
    try:
        yield
    finally:
        if previous is None:
            del os.environ[_ENV]
        else:
            os.environ[_ENV] = previous


def _registry() -> DatasetRegistry:
    registry = DatasetRegistry()
    registry.register(
        DatasetSpec(GOLFPOSE_NYCU_DATASET_ID, "GolfPose (test)", env_var=_ENV)
    )
    return registry


def _sequence(
    *, timebase: GolfPoseTimebaseV1 | None = None, positions: np.ndarray | None = None
) -> GolfPoseSequenceV1:
    positions = np.zeros((3, N_KEYPOINTS, 3)) if positions is None else positions
    times = np.arange(len(positions)) / 10.0
    start, end = float(times[0]), float(times[-1])
    return GolfPoseSequenceV1(
        subject_id="P01",
        swing_id="S001",
        frames=tuple(
            GolfPoseFrameV1(index, time, positions[index])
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


def _write(root: Path, sequence: GolfPoseSequenceV1, name: str = "swing.json") -> Path:
    path = root / name
    path.write_text(json.dumps(sequence.to_dict()), encoding="utf-8")
    return path


class TestLegalHold:
    def test_hold_is_enforced_before_any_read(self, tmp_path: Path) -> None:
        # The hold wins over the missing file: no payload is touched.
        with pytest.raises(HeldDatasetError, match="permission"):
            load_golfpose_sequence(tmp_path / "missing.json")
        with pytest.raises(HeldDatasetError, match="permission"):
            resolve_golfpose_local_root()

    def test_payload_outside_the_governed_root_is_rejected(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "governed"
        root.mkdir()
        outside = _write(tmp_path, _sequence(timebase=_VERIFIED), "outside.json")
        with _env_root(root), pytest.raises(LocalOnlyError, match="outside"):
            load_golfpose_sequence(outside, registry=_registry())


class TestTimebaseGate:
    @pytest.mark.parametrize(
        ("timebase", "match"),
        [
            (GolfPoseTimebaseV1(), "unverified"),
            (GolfPoseTimebaseV1(mode="nominal_fps", rate_hz=60.0), "nominal_fps"),
        ],
    )
    def test_non_authoritative_timebase_is_refused(
        self, tmp_path: Path, timebase: GolfPoseTimebaseV1, match: str
    ) -> None:
        path = _write(tmp_path, _sequence(timebase=timebase))
        with _env_root(tmp_path), pytest.raises(GolfPoseTimebaseError, match=match):
            load_golfpose_sequence(path, registry=_registry())

    def test_verified_timebase_loads(self, tmp_path: Path) -> None:
        path = _write(tmp_path, _sequence(timebase=_VERIFIED))
        with _env_root(tmp_path):
            loaded = load_golfpose_sequence(path, registry=_registry())
        assert loaded.timebase.mode is TimebaseMode.VERIFIED_PTS
        assert loaded.is_timing_exact is True

    def test_override_keeps_the_unverified_label(self, tmp_path: Path) -> None:
        path = _write(tmp_path, _sequence())
        with _env_root(tmp_path):
            loaded = load_golfpose_sequence(
                path, registry=_registry(), allow_unverified_timebase=True
            )
        assert loaded.timebase.mode is TimebaseMode.UNVERIFIED


class TestKinematics:
    def test_unverified_timebase_is_refused_unless_overridden(self) -> None:
        with pytest.raises(GolfPoseTimebaseError, match="unverified"):
            keypoint_kinematics(_sequence())
        result = keypoint_kinematics(_sequence(), allow_unverified_timebase=True)
        assert isinstance(result, GolfPoseKinematicsV1)
        assert result.timebase_verified is False
        assert result.timebase_mode is TimebaseMode.UNVERIFIED

    def test_verified_linear_motion_has_exact_velocity(self) -> None:
        positions = np.zeros((3, N_KEYPOINTS, 3))
        positions[:, 0, 0] = np.arange(3, dtype=float)  # 1 m per 0.1 s
        result = keypoint_kinematics(_sequence(timebase=_VERIFIED, positions=positions))
        assert result.timebase_verified is True
        np.testing.assert_allclose(result.velocity_m_s[:, 0, 0], 10.0)
        np.testing.assert_allclose(result.speed_m_s[:, 0], 10.0)
