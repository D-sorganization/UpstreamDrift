"""Shared Python/JS motion-layer fixtures. All samples are synthetic (#18141)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from src.shared.python.motion_capture.swinglab_parsers import parse_c3d_bytes
from src.shared.python.motion_layers import (
    BodyTree,
    MotionLayerReplay,
    SourceSwing,
    preset_take,
    recompose_poses,
    reject_kinematic_replay,
    schedule,
    split_at,
)

from .test_swinglab_parsers import _make_c3d, _make_rw3

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
CONVERTER = "src.motion_capture.swinglab_viewer.replay_json"
RATE = 8
COUNT = 12
CHEST = ("C7", "CLAV", "STRN", "T10")
DISTAL = ("LUprArm", "RHand", "LHand", "Clubhead")
LABELS = (*CHEST, "Head", "Pelvis", *DISTAL)


def _poses(i: int) -> dict[str, np.ndarray]:
    """A moving, turning thorax and an independent arm swing in its local frame."""
    chest = np.eye(4)
    chest[:3, :3] = Rotation.from_euler("zx", [0.19 * i, -0.07 * i]).as_matrix()
    chest[:3, 3] = [0.03 * i, 0.04 * i, 1.2 + 0.01 * i]
    hands = 0.02 * i
    offsets = [
        (0, 0, 0.2),
        (0.12, 0, 0.1),
        (0.09, 0.02, -0.1),
        (0, 0, -0.12),
        (0, 0, 0.4),
        (0, 0, -0.4),
        (0.1, 0.2, hands),
        (0.5, hands, -0.2),
        (0.48, hands, -0.2),
        (0.8, hands, -0.9),
    ]
    result = {"thorax": chest}
    for item, xyz in zip(LABELS, offsets, strict=True):
        local = np.eye(4)
        local[:3, 3] = xyz
        result[item] = chest @ local
    return result


def shared_fixture(folder: Path) -> None:
    """Write the real v1 archive, the pose oracle, and matched C3D and RW3 inputs."""
    source = [_poses(i) for i in range(COUNT)]
    xyz = np.array([[frame[key][:3, 3] for key in LABELS] for frame in source])
    for name, scale in (("rigid", -1.0), ("integers", 0.1)):
        raw = _make_c3d(xyz * 1000, LABELS, rate=RATE, scale=scale)
        (folder / f"{name}.c3d").write_bytes(raw)
        parsed = parse_c3d_bytes(raw)
        assert parsed.residuals is not None and parsed.camera_masks is not None
        reference = {
            "xyz": parsed.positions_m.tolist(),
            "residuals": parsed.residuals.tolist(),
            "masks": parsed.camera_masks.tolist(),
        }
        (folder / f"{name}.json").write_text(json.dumps(reference), encoding="utf-8")
    for name, options in (("lost", {"occ": (7, 1)}), ("dec", {"proc": 85})):
        (folder / f"{name}.c3d").write_bytes(
            _make_c3d(xyz * 1000, LABELS, rate=RATE, **options)
        )
    (folder / "rigid.rw3").write_text(
        _make_rw3(xyz, LABELS, rate=RATE, units="m"), encoding="utf-8"
    )
    xyz[-1, 2, 1] += 0.08
    (folder / "poor.c3d").write_bytes(_make_c3d(xyz * 1000, LABELS, rate=RATE))

    tree = BodyTree(
        {"thorax": None, **dict.fromkeys(LABELS, "thorax")},
        {"pivot": "thorax", "arm": "LUprArm"},
    )
    split = split_at(tree, "thorax", keep_proximal=(*CHEST, "Head", "Pelvis"))
    takes = [
        preset_take(key, 0, (COUNT - 1) / RATE, rate=1, freeze_s=3 / RATE)
        for key in ("arms", "pivot", "full")
    ]
    frames = schedule(takes, fps=RATE)
    times = np.arange(COUNT) / RATE
    swing = SourceSwing(times, np.column_stack([times, 2 * times]), ("pivot", "arm"))
    replay = MotionLayerReplay.build(swing, split, frames, lambda q: 0.006 * q[0])
    replay.save(folder / "input.npz")
    result = []
    for frame in frames:
        pose = recompose_poses(
            source[round(frame.pivot_time_s * RATE)],
            source[round(frame.arm_time_s * RATE)],
            split,
        )
        result.append([pose[k][:3, 3].tolist() for k in LABELS])
    (folder / "oracle.json").write_text(json.dumps(result), encoding="utf-8")


def convert(folder: Path) -> subprocess.CompletedProcess[str]:
    """Drive the documented CLI, independent of whether a browser is installed."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            CONVERTER,
            str(folder / "input.npz"),
            str(folder / "replay.json"),
            "--fps",
            str(RATE),
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


@pytest.mark.parametrize(
    "fps", [True, np.bool_(True), 0, -1, float("nan"), float("inf"), 10**400]
)
def test_invalid_rate_is_rejected_before_reading(tmp_path: Path, fps: float) -> None:
    from src.motion_capture.swinglab_viewer.replay_json import browser_record

    with pytest.raises(ValueError, match="frame rate"):
        browser_record(tmp_path / "missing.npz", fps)


@pytest.mark.parametrize(
    "manifest", ["[]", "[" * 5000 + "]" * 5000], ids=["list", "nested"]
)
def test_invalid_manifest_is_a_format_error(tmp_path: Path, manifest: str) -> None:
    from src.motion_capture.swinglab_viewer.replay_json import browser_record

    path = tmp_path / "invalid.npz"
    np.savez(path, manifest=manifest)
    with pytest.raises(ValueError, match="archive"):
        browser_record(path, RATE)


def test_browser_record_matches_core_and_cannot_be_dynamics_input(
    tmp_path: Path,
) -> None:
    shared_fixture(tmp_path)
    result = convert(tmp_path)
    assert result.returncode == 0, result.stderr
    data = json.loads((tmp_path / "replay.json").read_text(encoding="utf-8"))
    replay = MotionLayerReplay.load(tmp_path / "input.npz")
    assert data["manifest"] == replay.manifest()
    assert data["fps"] == RATE
    assert data["arrays"] == {k: v.tolist() for k, v in replay.arrays.items()}
    for record in (data, data["manifest"]):
        with pytest.raises(ValueError, match="Kinematic replay"):
            reject_kinematic_replay(record)
        assert record["notice"] == replay.manifest()["notice"]
    assert convert(tmp_path).returncode != 0  # preserve an existing output


@pytest.mark.parametrize(
    "invalid",
    [{"schema": "motion-layers/v2"}, {"kinematic_replay": False}, {"notice": "Live"}],
)
def test_rejects_unflagged_or_unknown_archive(
    tmp_path: Path, invalid: dict[str, Any]
) -> None:
    shared_fixture(tmp_path)
    replay = MotionLayerReplay.load(tmp_path / "input.npz")
    archive: dict[str, Any] = dict(replay.arrays)
    archive["manifest"] = json.dumps(replay.manifest() | invalid)
    np.savez(tmp_path / "input.npz", **archive)
    result = convert(tmp_path)
    assert result.returncode and "ValueError" in result.stderr
    assert not (tmp_path / "replay.json").exists()


if __name__ == "__main__":
    shared_fixture(Path(sys.argv[1]))
