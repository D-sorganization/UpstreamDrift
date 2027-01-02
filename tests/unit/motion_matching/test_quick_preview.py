"""Quick visual preview of a match (#18582), on synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.shared.python.motion_matching import quick_preview as qp

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[3]
LABELS = ("LShoulder", "RShoulder", "LToe", "RToe", "Club")
OFFSET_M = 0.01


def _write_results(path: Path, n: int = 60) -> Path:
    """A golfer facing +y (left is -x) swinging one club marker round a circle."""
    t = np.linspace(0.0, 1.2, n)
    body = [[-0.2, 0, 1.4], [0.2, 0, 1.4], [-0.25, 0.1, 0], [0.25, 0.1, 0]]
    angle = np.interp(t, [0.0, 0.2, 0.7, 0.9, 1.2], [0.0, 0.0, 2.4, 0.0, -2.4])
    y = np.full(n, 0.6)
    club = np.stack([np.sin(angle), y, 1.2 - 1.15 * np.cos(angle)], axis=1)
    target = np.concatenate([np.tile(body, (n, 1, 1)), club[:, None, :]], axis=1)
    np.savez(
        path,
        time_s=t,
        markers_m=target + np.array([0.0, 0.0, OFFSET_M]),
        target_m=target,
        valid=np.ones(target.shape[:2], dtype=bool),
        labels=np.array(LABELS),
    )
    return path


def test_errors_are_marker_distances_in_mm(tmp_path: Path) -> None:
    data = qp.load_preview_data(_write_results(tmp_path / "r.npz"))
    errors = qp.preview_errors(data)
    assert errors.overall_rms_mm == pytest.approx(10.0)
    assert errors.frame_rms_mm.shape == (60,)
    assert errors.frame_max_mm[0] == pytest.approx(10.0)


def test_key_frames_are_ordered_and_can_be_overridden(tmp_path: Path) -> None:
    data = qp.load_preview_data(_write_results(tmp_path / "r.npz"))
    frames, source = qp.key_frames(data)
    assert frames["address"] == 0 and frames["finish"] == 59
    assert 0 < frames["top"] < frames["impact"] < 59
    assert source != "supplied"
    frames, source = qp.key_frames(data, {"top": 30, "impact": 45})
    assert (frames["top"], frames["impact"], source) == (30, 45, "supplied")
    with pytest.raises(ValueError, match="impact"):
        qp.key_frames(data, {"impact": 60})


def test_views_face_the_golfer_and_look_down_the_line(tmp_path: Path) -> None:
    data = qp.load_preview_data(_write_results(tmp_path / "r.npz"))
    views = qp.view_axes(data)
    np.testing.assert_allclose(views["face_on"][0], [-1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(views["down_the_line"][0], [0.0, 1.0, 0.0], atol=1e-9)
    left = qp.view_axes(data, left_handed=True)
    np.testing.assert_allclose(left["down_the_line"][0], [0.0, -1.0, 0.0], atol=1e-9)


def test_word_labels_pair_and_unseen_frames_are_null(tmp_path: Path) -> None:
    results = _write_results(tmp_path / "r.npz")
    with np.load(results) as npz:
        arrays = dict(npz)
    sides = ("LeftArm", "RightArm", "LeftToe", "RightToe", "Club")
    arrays["labels"], arrays["valid"][0] = np.array(sides), False
    np.savez(results, **arrays)
    face_on = qp.view_axes(qp.load_preview_data(results))["face_on"][0]
    np.testing.assert_allclose(face_on, [-1.0, 0.0, 0.0], atol=1e-9)
    qp.render_preview(results, tmp_path)
    text = (tmp_path / "summary.json").read_text("utf-8")
    assert "NaN" not in text
    assert json.loads(text)["events"]["address"]["rms_mm"] is None


def test_failed_checks_come_from_the_receipt() -> None:
    assert qp.failed_checks(None) is None
    failed = qp.failed_checks({"whole_marker_rmse_m": 0.9})
    assert failed is not None
    assert any(line.startswith("whole_marker_rmse_m: 0.9") for line in failed)
    assert any("missing" in line for line in failed)


def test_render_writes_stamped_stills_sheet_summary_and_clip(tmp_path: Path) -> None:
    results = _write_results(tmp_path / "r.npz")
    (tmp_path / "receipt.json").write_text(
        json.dumps({"whole_marker_rmse_m": 0.9}), encoding="utf-8"
    )
    files, _ = qp.render_preview(results, tmp_path / "out", clip="gif")
    names = {p.name for p in files}
    for event in ("address", "top", "impact", "finish"):
        assert {f"{event}_face_on.png", f"{event}_down_the_line.png"} <= names
    assert {"sheet.png", "preview.gif", "summary.json"} <= names
    assert all(p.stat().st_size > 0 for p in files)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text("utf-8"))
    assert summary["stamp"] == qp.STAMP
    assert summary["failed_checks"]
    assert summary["overall_rms_mm"] == pytest.approx(10.0)


def test_command_line_runs_end_to_end(tmp_path: Path) -> None:
    results = _write_results(tmp_path / "r.npz")
    script = REPO_ROOT / "scripts" / "preview_match.py"
    command = [sys.executable, str(script), str(results), "--out", str(tmp_path)]
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=50, check=False
    )
    assert done.returncode == 0, done.stderr
    assert "sheet.png" in done.stdout
    assert "not run" in done.stdout
