"""A local arm comparison must preserve measured rows and omit identifying data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.export_arm_examples import export_example
from scripts.motion_capture.export_local_arms import arm_document, main
from src.shared.python.motion_matching.tour_capture_contract import TourCapture

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]


def _capture() -> TourCapture:
    names = tuple(
        s + site for s in "RL" for site in ("ShoulderBack", "ElbowOut", "WristTop")
    )
    points = np.tile([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], (4, 2, 1))
    valid: np.ndarray = np.ones((4, 6), dtype=bool)
    valid[1, 0] = False
    points[2, 5] = [0, 0, 0]
    return TourCapture(np.arange(4) / 240, names, points, valid, "PRIVATE_DIGEST")


def test_reviewed_events_need_no_club_and_mask_invalid_finite_coordinates() -> None:
    result = arm_document(_capture(), {"top": 0, "impact": 2})
    assert result["events"] == {"top": 0, "impact": 2}
    assert "reviewed" in result["provenance"]["source"].lower()
    assert "PRIVATE_DIGEST" not in json.dumps(result, allow_nan=False)
    assert result["channels"]["r_elbow"]["values"] == [90, None, 90, 90]
    assert result["channels"]["l_elbow"]["values"] == [90, 90, None, 90]
    assert result["times"] == list(np.arange(4) / 240)


@pytest.mark.parametrize(
    "events",
    [
        {},
        {"strike": 1},
        {"impact": True},
        {"impact": 1.5},
        {"impact": 4},
        {"top": -1},
        {"top": 3, "impact": 2},
        {"impact": 2, "finish": 2},
    ],
)
def test_invalid_event_contract(events: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        arm_document(_capture(), events)


def test_missing_labels_or_club_do_not_produce_a_guessed_event() -> None:
    c = _capture()
    with pytest.raises(ValueError, match="ShoulderBack"):
        arm_document(
            TourCapture(c.time_s, c.labels[1:], c.points_m[:, 1:], c.valid[:, 1:]),
            {"impact": 1},
        )
    with pytest.raises(ValueError, match="event"):
        arm_document(c, None)


@pytest.mark.parametrize("club", ["driver", "iron"])
def test_cli_matches_shipped_angles_without_fabricating_baseline(
    tmp_path: Path, club: str
) -> None:
    pytest.importorskip("ezc3d")
    path = ROOT / "data" / f"C3D_TA_{club.title()}.c3d"
    out = tmp_path / "personal-identifier.json"
    args = [str(path), str(out), "--y-up"]
    main(args)
    payload = out.read_text(encoding="utf-8")
    assert "personal-identifier" not in payload and path.name not in payload
    doc = json.loads(payload)
    expected = export_example(club)
    for key in ["times", "channels"]:
        assert doc[key] == expected[key]
    expected["events"].pop("tour_baseline_impact")
    assert doc["events"] == expected["events"]
    assert "estimated" in doc["provenance"]["source"].lower()
    with pytest.raises(SystemExit):
        main(args)
    assert out.read_text(encoding="utf-8") == payload


def test_y_up_and_unique_event_names_are_explicit(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = [str(ROOT / "data/C3D_TA_Driver.c3d"), str(out)]
    for extra in [
        [],
        ["--y-up", "--event", "impact=1", "--event", "impact=2"],
        ["--y-up", "--event", "impact=0.1"],
    ]:
        with pytest.raises(SystemExit):
            main(args + extra)
        assert not out.exists()


def test_auto_alignment_needs_a_moving_measured_club() -> None:
    from src.shared.python.swing_comparison.motion import CAPTURE_A_CLUBHEAD_LABELS

    c = _capture()
    club = np.ones((4, 3, 3))
    points = np.concatenate((c.points_m, club), axis=1)
    valid = np.ones(points.shape[:2], dtype=bool)
    full = TourCapture(c.time_s, c.labels + CAPTURE_A_CLUBHEAD_LABELS, points, valid)
    with pytest.raises(ValueError, match="event"):
        arm_document(full, None)


def test_auto_impact_does_not_use_an_unobserved_head() -> None:
    pytest.importorskip("ezc3d")
    from src.shared.python.motion_matching.tour_capture_contract import (
        load_tour_capture,
    )
    from src.shared.python.swing_comparison.motion import CAPTURE_A_CLUBHEAD_LABELS

    c = load_tour_capture(ROOT / "data/C3D_TA_Driver.c3d")
    mask = c.valid.copy()
    mask[473:478, [c.index(label) for label in CAPTURE_A_CLUBHEAD_LABELS]] = False
    missing = TourCapture(c.time_s, c.labels, c.points_m, mask)
    with pytest.raises(ValueError, match="event"):
        arm_document(missing, None)


def test_sparse_option_keeps_measured_side_without_filling_the_other(
    tmp_path: Path,
) -> None:
    ezc3d = pytest.importorskip("ezc3d")
    path = tmp_path / "arms.c3d"
    raw = ezc3d.c3d(str(ROOT / "data/C3D_TA_Driver.c3d"))
    index = raw["parameters"]["POINT"]["LABELS"]["value"].index("LWristTop")
    raw["data"]["points"][:3, index, 10:] = np.nan
    raw["data"]["meta_points"]["residuals"][0, index, 10:] = -1
    raw.write(str(path))
    out = tmp_path / "arms.json"
    args = [str(path), str(out), "--y-up", "--event", "impact=475"]
    with pytest.raises(SystemExit):
        main(args)
    assert not out.exists()
    main(args + ["--keep-sparse-arms"])
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["events"] == {"impact": 475}
    assert doc["channels"]["l_elbow"]["values"][475] is None
    assert doc["channels"]["r_elbow"]["values"][475] == pytest.approx(128.43960752)
    assert "sparse" in doc["provenance"]["source"]


def test_no_observed_triplets_are_not_exportable() -> None:
    c = _capture()
    with pytest.raises(ValueError, match="measured"):
        arm_document(
            TourCapture(c.time_s, c.labels, c.points_m, np.zeros_like(c.valid)),
            {"impact": 1},
        )
