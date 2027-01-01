"""Observed-only residual inspection for individual markers and phases."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.engine_core.engine_availability import skip_if_unavailable
from src.tools.tour_matching_viewer.core import (
    MultiCandidateReplay,
    ReplayData,
    compute_residual_summary,
)

pytestmark = pytest.mark.unit

SPEC_PATH = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/full_body_spec_v1.json"
)


def trial(*, empty=False):
    """A hidden outlier, two equal valid peaks, and an entirely absent column."""
    positions = np.zeros((10, 3, 3))
    positions[0, 0, 0] = 40.0
    positions[1:3, 0, :2] = [0.003, 0.004]
    positions[4, 1, 0] = 1.0
    mask = np.zeros((10, 3), dtype=bool)
    if not empty:
        mask[1:3, 0] = True
        mask[4, 1] = True
        mask[7, 0] = True
    return ReplayData(
        np.arange(10) * 0.01,
        np.zeros((10, 0)),
        model_markers_m=positions,
        target_markers_m=np.zeros_like(positions),
        valid_mask=mask,
        marker_names=("Hand", "Head", "Missing"),
    )


def test_excludes_finite_fill_and_preserves_first_real_peak_and_input():
    replay = trial()
    summary = compute_residual_summary(replay)
    assert summary.worst_frame_for_marker(" hand ") == 1
    assert summary.worst_frame_for_marker(0) == 1
    assert summary.worst_frame_for_marker("Head") == 4
    assert summary.worst_frame_for_marker(2) is None
    assert (
        summary.worst_frame_for_phase("Impact") == 7
    )  # measured zero after empty frame
    assert summary.worst_frame_for_phase("Finish") is None
    assert summary.worst_frame_idx == 4
    assert summary.frame_residuals[1].rms_error_m == pytest.approx(0.005)
    assert replay.model_markers_m is not None
    assert replay.model_markers_m[0, 0, 0] == 40.0


@pytest.mark.parametrize("key", [-1, 3, 40])
def test_indices_do_not_wrap_or_invent_a_frame(key):
    with pytest.raises(IndexError):
        compute_residual_summary(trial()).worst_frame_for_marker(key)


def test_distinguishes_no_observations_from_perfect_fit():
    summary = compute_residual_summary(trial(empty=True))
    assert not summary.has_observations
    assert summary.worst_frame_for_marker(0) is None
    assert summary.worst_frame_for_phase("Top") is None
    zeros = np.zeros((2, 1, 3))
    observed = compute_residual_summary(
        ReplayData(np.arange(2.0), np.zeros((2, 0)), zeros, zeros)
    )
    assert observed.has_observations
    assert observed.worst_frame_for_marker(0) == 0


def test_nonfinite_pairs_are_unavailable_even_without_a_mask():
    model = np.array([[[np.nan, 0, 0], [3.0, 4.0, 0]], [[1.0, 0, 0], [0, 0, 0]]])
    target = np.zeros_like(model)
    target[1, 1, 2] = np.inf
    replay = ReplayData(np.arange(2.0), np.zeros((2, 0)), model, target)
    summary = compute_residual_summary(replay)
    assert summary.worst_frame_for_marker(1) == 0
    assert summary.worst_frame_for_marker(0) == 1
    assert summary.worst_frame_idx == 0
    assert summary.max_marker_error_m == 5.0
    assert [f.valid_markers for f in summary.frame_residuals] == [1, 1]
    assert summary.mean_rms_m == 3.0
    assert MultiCandidateReplay((("A", replay),)).get_per_engine_rms(0) == {"A": 5.0}


def _with_coordinates(empty):
    names = tuple(json.loads(SPEC_PATH.read_text(encoding="utf-8"))["coordinate_order"])
    return replace(
        trial(empty=empty),
        coordinates=np.zeros((10, len(names))),
        coordinate_names=names,
    )


@skip_if_unavailable("pyqt6")
def test_empty_selection_leaves_viewer_in_place_and_reload_restores_jump(qtbot):

    from PyQt6.QtWidgets import QLabel, QPushButton

    from src.tools.tour_matching_viewer.gui import TourMatchingViewerWidget

    viewer = TourMatchingViewerWidget(spec_path=SPEC_PATH)
    qtbot.addWidget(viewer)

    def load(empty):
        data = _with_coordinates(empty)
        viewer.load_replay_data(data, candidate_hash="candidate")
        return data

    load(False)
    jump = next(
        b for b in viewer.findChildren(QPushButton) if b.text() == "Worst Residual"
    )
    jump.click()
    assert viewer.current_frame == 4
    assert viewer.select_worst_marker("Missing") == 4
    assert viewer.select_worst_phase("Finish") == 4
    assert viewer.current_rendered_frame_index == 4
    assert viewer.select_worst_marker("Hand") == 1
    absent = load(True)
    assert not jump.isEnabled()
    present = load(False)
    assert jump.isEnabled()
    viewer.load_multi_candidates([("mujoco", absent), ("drake", present)])
    assert not jump.isEnabled()
    viewer.load_multi_candidates([("drake", present), ("mujoco", absent)])
    assert jump.isEnabled()
    assert viewer.select_worst_marker("Head") == 4
    load(True)
    assert any(
        "RMS: unavailable" in label.text() for label in viewer.findChildren(QLabel)
    )


def test_incomplete_mask_never_authorizes_later_observations():

    replay = replace(trial(), valid_mask=np.ones((9, 3), dtype=bool))
    with pytest.raises(ValueError, match="mask"):
        compute_residual_summary(replay)


def test_model_only_preview_has_no_marker_peak():

    replay = replace(trial(), target_markers_m=None, valid_mask=None)
    summary = compute_residual_summary(replay)
    assert not summary.has_observations
    assert summary.worst_frame_for_marker("Hand") is None


def test_still_and_video_captions_preserve_empty_and_measured_values(
    tmp_path, monkeypatch
):
    from matplotlib.figure import Figure
    from src.tools.tour_matching_viewer.core import (
        export_board_ready_still,
        export_board_ready_video,
    )

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    replay = _with_coordinates(False)
    captions = []
    original = Figure.suptitle

    def record(self, caption, **kwargs):
        captions.append(caption)
        return original(self, caption, **kwargs)

    monkeypatch.setattr(Figure, "suptitle", record)
    export_board_ready_still(replay, spec, 0, tmp_path / "review.png")
    export_board_ready_video(replay, spec, tmp_path / "review.gif", max_frames=2)
    assert "RMS Error: unavailable" in captions[0]
    assert "RMS: unavailable" in captions[1]
    assert "RMS: 5.00 mm" in captions[2]
