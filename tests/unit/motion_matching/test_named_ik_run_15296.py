"""A pipeline trajectory names its columns, so a receipt needs no hand-copied value.

Synthetic arrays only (Refs #15296); not evidence about any capture.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.motion_matching import kinematic_fit_measurement as fit
from src.shared.python.motion_matching.pipeline import cli

pytestmark = pytest.mark.unit

FRAMES = 6
TIMES = np.arange(FRAMES) / 360.0
LABELS = tuple(f"{s}{n}" for s in "LR" for n in ("ShoulderTop", "ElbowOut", "WristTop"))
COORDINATES = ("REInput", "TranslationInputX", "LEInput")
EVENTS = {"address": 0, "impact": 4}
BEND = 0.4


def _save(folder: Path, error_m: float, bend: float, labels=LABELS) -> Path:
    """Write a run through the pipeline's own writer; the lead elbow is bent."""
    folder.mkdir()
    shape = (FRAMES, len(labels))
    lane = SimpleNamespace(times=TIMES, valid=np.ones(shape, bool), labels=labels)
    q = np.tile([-1.2, 0.5, -bend], (FRAMES, 1))
    errors = np.full(shape, error_m)
    cli._save_ik_trajectory(
        SimpleNamespace(out_dir=folder), lane, COORDINATES, q, q, errors, errors
    )
    return folder / "ik_trajectory.npz"


def _capture() -> fit.ArmCapture:
    """Marker arms flexed by ``BEND`` with the elbow marker off the arm's plane."""
    arm = np.array(
        [
            [0.0, 0.0, 0.34],
            [0.0, 0.035, 0.0],
            [0.28 * np.sin(BEND), 0.0, -0.28 * np.cos(BEND)],
        ]
    )
    points = np.tile(np.concatenate([arm, arm + [0.0, 0.4, 0.0]]), (FRAMES, 1, 1))
    return fit.ArmCapture(points, np.ones(points.shape[:2], bool), LABELS)


def _receipt(before: Path, after: Path) -> dict:
    return fit.build_receipt_from_runs(
        fit.load_named_ik_run(before),
        fit.load_named_ik_run(after),
        _capture(),
        preset_id="tour_average_driver",
        events=EVENTS,
        lead_side="L",
    )


def test_pipeline_file_names_its_columns_and_gives_the_model_elbow(tmp_path) -> None:
    run = fit.load_named_ik_run(_save(tmp_path / "a", 0.01, BEND))
    assert run.labels == LABELS
    assert run.coordinates == COORDINATES
    np.testing.assert_allclose(run.elbow_trace("L").angle_rad, BEND)
    np.testing.assert_allclose(run.elbow_trace("R").angle_rad, 1.2)
    with pytest.raises(ValueError, match="side"):
        run.elbow_trace("X")


def test_slight_hyperextension_is_a_bend_like_the_marker_angle(tmp_path) -> None:
    run = fit.load_named_ik_run(_save(tmp_path / "a", 0.01, -0.05))
    np.testing.assert_allclose(run.elbow_trace("L").angle_rad, 0.05)


def test_receipt_comes_from_the_two_files_and_the_capture(tmp_path) -> None:
    receipt = _receipt(
        _save(tmp_path / "a", 0.02, 0.9), _save(tmp_path / "b", 0.01, BEND + 0.05)
    )
    impact = receipt["lead_elbow_flexion"]["impact"]
    assert impact["model_angle_rad"] == pytest.approx(BEND + 0.05)
    assert impact["marker_derived_angle_rad"] == pytest.approx(BEND)
    assert receipt["marker_rms_segments"]["left_arm"] == pytest.approx(
        {"rms_before_m": 0.02, "rms_after_m": 0.01}
    )


def test_runs_with_different_marker_columns_are_refused(tmp_path) -> None:
    before = _save(tmp_path / "a", 0.02, BEND)
    with pytest.raises(ValueError, match="same marker columns"):
        _receipt(before, _save(tmp_path / "b", 0.01, BEND, LABELS[::-1]))


@pytest.mark.parametrize("key", ["marker_labels", "coordinate_names", "q"])
def test_an_unnamed_or_misnamed_file_is_refused(tmp_path, key: str) -> None:
    path = _save(tmp_path / "a", 0.01, BEND)
    with np.load(path) as data:
        arrays = dict(data)
    np.savez(path, **{k: v for k, v in arrays.items() if k != key})
    with pytest.raises(ValueError, match=key):
        fit.load_named_ik_run(path)
    np.savez(path, **(arrays | {key: arrays[key][:-1]}))
    with pytest.raises(ValueError, match="one name per column|shape"):
        fit.load_named_ik_run(path)
