"""CMU Subject 64 44-marker C3D -> BodyTarget mapping tests (#15786 WP-5).

Red-first TDD & DbC tests for mapping the CMU Subject 64 Plug-in-Gait
marker set (``64_01.c3d``..``64_15.c3d``) into canonical ``BodyTarget``
trajectories with explicit club-marker provenance.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.body_target import BodyTarget
from src.shared.python.motion_matching.club_target import AlignOptions
from src.shared.python.motion_matching.loaders.cmu_subject64 import (
    CMU_SUBJECT64_CLUB_MARKERS,
    CMU_SUBJECT64_MARKER_MAP,
    CMU_SUBJECT64_SAMPLE_RATE_HZ,
    CmuSubject64TrialMapping,
    classify_cmu_subject64_trial,
    load_cmu_subject64_body_target,
)
from tests.helpers.ezc3d_support import require_ezc3d

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CMU_64_DIR = REPO_ROOT / "data" / "cmu_mocap" / "subject_64"
CMU_64_01 = CMU_64_DIR / "64_01.c3d"
CMU_64_11 = CMU_64_DIR / "64_11.c3d"


def test_marker_map_has_unique_canonical_targets_and_wrist_markers() -> None:
    """Every CMU source marker maps to a unique canonical BodyTarget name."""
    targets = list(CMU_SUBJECT64_MARKER_MAP.values())
    assert len(targets) >= 20
    assert len(set(targets)) == len(targets)
    assert "RWristTop" in targets
    assert "LWristTop" in targets
    for src_name in CMU_SUBJECT64_MARKER_MAP:
        assert src_name.startswith("Subject1:")
        assert src_name not in CMU_SUBJECT64_CLUB_MARKERS


def test_classify_cmu_subject64_trial_distinguishes_swings_and_putts() -> None:
    """64_01..64_10 are golf swings; 64_11..64_15 are putts; others fail closed."""
    for idx in range(1, 11):
        assert classify_cmu_subject64_trial(f"64_{idx:02d}") == "golf_swing"
    for idx in range(11, 16):
        assert classify_cmu_subject64_trial(f"64_{idx:02d}") == "putt"
    with pytest.raises(PreconditionError):
        classify_cmu_subject64_trial("64_99")


@pytest.mark.skipif(not CMU_64_01.is_file(), reason="CMU 64_01.c3d not present")
def test_load_cmu_subject64_swing_produces_validated_body_target() -> None:
    """64_01.c3d maps into a validated Z-up BodyTarget with club provenance."""
    require_ezc3d()
    opts = AlignOptions(
        sample_rate_hz=CMU_SUBJECT64_SAMPLE_RATE_HZ, simulation_time_s=3.0
    )
    mapping = load_cmu_subject64_body_target(CMU_64_01, opts=opts)
    assert isinstance(mapping, CmuSubject64TrialMapping)
    assert mapping.trial_id == "64_01"
    assert mapping.trial_kind == "golf_swing"
    assert mapping.club_marker_status == "wep_markers_present"
    assert mapping.club_markers_present == CMU_SUBJECT64_CLUB_MARKERS
    assert isinstance(mapping.body_target, BodyTarget)
    assert mapping.body_target.marker_names == tuple(CMU_SUBJECT64_MARKER_MAP.values())
    assert mapping.body_target.marker_xyz.shape[1] == len(CMU_SUBJECT64_MARKER_MAP)
    assert "Subject1:RHEE-1" in mapping.unmapped_markers


@pytest.mark.skipif(not CMU_64_11.is_file(), reason="CMU 64_11.c3d not present")
def test_load_cmu_subject64_putt_classifies_putt_trial() -> None:
    """64_11.c3d is classified as a putt and produces a valid BodyTarget."""
    require_ezc3d()
    opts = AlignOptions(
        sample_rate_hz=CMU_SUBJECT64_SAMPLE_RATE_HZ, simulation_time_s=3.0
    )
    mapping = load_cmu_subject64_body_target(CMU_64_11, opts=opts)
    assert mapping.trial_id == "64_11"
    assert mapping.trial_kind == "putt"
    assert isinstance(mapping.body_target, BodyTarget)


def test_load_cmu_subject64_records_absent_club_markers_transparently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When WEP1..3 are absent, club_marker_status reports 'absent' without guessing."""
    fake_c3d = tmp_path / "64_05.c3d"
    fake_c3d.write_bytes(b"fake-c3d")

    n_frames = 24
    times = np.arange(n_frames, dtype=np.float64) / 120.0
    rows: list[dict[str, object]] = []
    for marker_idx, src_name in enumerate(CMU_SUBJECT64_MARKER_MAP):
        for frame_idx, t in enumerate(times):
            # Give wrist markers a clear speed peak around mid-trial.
            dx = (
                0.02 * np.sin(np.pi * frame_idx / (n_frames - 1))
                if "WRB" in src_name
                else 0.0
            )
            rows.append(
                {
                    "frame": frame_idx,
                    "time": t,
                    "marker": src_name,
                    "x": 0.1 * (marker_idx % 5) + dx,
                    "y": 1.0 + 0.05 * (marker_idx // 5),
                    "z": 0.2,
                }
            )
    df = pd.DataFrame(rows)
    meta = SimpleNamespace(
        frame_count=n_frames,
        frame_rate=120.0,
        marker_labels=list(CMU_SUBJECT64_MARKER_MAP.keys()),
        events=[],
    )

    class _FakeReader:
        def __init__(self, _path: Path) -> None:
            pass

        def get_metadata(self) -> SimpleNamespace:
            return meta

        def points_dataframe(self, **_kwargs: object) -> pd.DataFrame:
            return df

    monkeypatch.setattr(
        "src.shared.python.motion_matching.loaders.cmu_subject64._import_c3d_reader_class",
        lambda: _FakeReader,
    )

    opts = AlignOptions(
        sample_rate_hz=120.0, simulation_time_s=0.15, time_alignment="none"
    )
    mapping = load_cmu_subject64_body_target(fake_c3d, opts=opts)
    assert mapping.trial_id == "64_05"
    assert mapping.trial_kind == "golf_swing"
    assert mapping.club_markers_present == ()
    assert mapping.club_marker_status == "absent"


def test_load_cmu_subject64_fails_closed_on_missing_file_or_bad_map(
    tmp_path: Path,
) -> None:
    """Missing C3D path or duplicate target names fail closed via DbC preconditions."""
    with pytest.raises(PreconditionError):
        load_cmu_subject64_body_target(tmp_path / "64_01.c3d")
    if CMU_64_01.is_file():
        with pytest.raises(PreconditionError):
            load_cmu_subject64_body_target(
                CMU_64_01,
                marker_map={"Subject1:LFWT": "WaistLeft", "Subject1:RFWT": "WaistLeft"},
            )
