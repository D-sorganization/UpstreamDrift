"""Marker-derived elbow flexion at address and impact (#15296).

#15296 asks for lead elbow flexion at address and at impact "against what the
markers show directly". The markers sit on the skin outside the joints, so the
raw shoulder-elbow-wrist marker angle is biased by the elbow marker's lateral
offset. ``elbow_flexion_at_events`` removes the stated offset, reports the
range the angle takes when the offsets are wrong by the stated doubt, and
``elbow_flexion_receipt_rows`` builds the rows the kinematic-fit receipt gate
(#16821) reads.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.motion_matching.marker_arm_sizing import ArmMarkerSettings
from src.shared.python.motion_matching.marker_elbow_flexion import (
    ModelElbowTrace,
    compare_elbow_flexion,
    elbow_flexion_at_events,
    elbow_flexion_receipt_rows,
    elbow_flexion_series,
)

pytestmark = pytest.mark.unit
UPPER_M, FORE_M = 0.30, 0.27
LABELS = (
    "LShoulderTop",
    "LElbowOut",
    "LWristTop",
    "RShoulderTop",
    "RElbowOut",
    "RWristTop",
)


def _arm(flexion: float, side: float, s: ArmMarkerSettings, turn: np.ndarray):
    """Three skin markers on an arm flexed by ``flexion`` in its own plane.

    The arm plane is x-z; the elbow marker sits off the plane along y (the
    lateral side), the wrist marker in the plane, at right angles to the
    forearm, as :class:`ArmMarkerSettings` states.
    """
    shoulder = np.array([0.0, 0.2 * side, 1.4])
    down = np.array([0.0, 0.0, -1.0])
    fore = np.array([math.sin(flexion), 0.0, -math.cos(flexion)])
    perp = np.array([math.cos(flexion), 0.0, math.sin(flexion)])
    elbow = UPPER_M * down
    wrist = elbow + FORE_M * fore
    local = (
        -s.shoulder_marker_above_joint_m * down,
        elbow + np.array([0.0, s.elbow_marker_from_joint_m * side, 0.0]),
        wrist + s.wrist_marker_from_joint_m * perp,
    )
    return [shoulder + turn @ p for p in local]


def _capture(flexions: dict[str, np.ndarray], s: ArmMarkerSettings | None = None):
    """Both arms through a flexion series per side, each frame rotated freely."""
    s = s or ArmMarkerSettings()
    frames = len(flexions["L"])
    rng = np.random.default_rng(7)
    points = np.zeros((frames, 6, 3))
    for k in range(frames):
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        for arm, letter in enumerate(("L", "R")):
            side = 1.0 if letter == "L" else -1.0
            markers = _arm(float(flexions[letter][k]), side, s, turn)
            points[k, 3 * arm : 3 * arm + 3] = markers
    return points, np.ones((frames, 6), dtype=bool)


def _no_wrist_offset() -> ArmMarkerSettings:
    return ArmMarkerSettings(wrist_marker_from_joint_m=0.0)


def test_series_recovers_flexion_with_elbow_offset_removed() -> None:
    truth = np.radians(np.linspace(5.0, 120.0, 12))
    s = _no_wrist_offset()
    points, valid = _capture({"L": truth, "R": truth}, s)
    series = elbow_flexion_series(points, valid, LABELS, "L", s)
    assert np.allclose(series, truth, atol=1e-9)


def test_raw_marker_angle_is_biased_without_the_offset_correction() -> None:
    truth = np.radians(np.full(4, 15.0))
    s = _no_wrist_offset()
    points, valid = _capture({"L": truth, "R": truth}, s)
    naive = ArmMarkerSettings(
        elbow_marker_from_joint_m=0.0, wrist_marker_from_joint_m=0.0
    )
    biased = elbow_flexion_series(points, valid, LABELS, "L", naive)
    assert np.all(np.abs(biased - truth) > np.radians(0.5))


def test_invalid_frames_are_nan_and_lost_markers_do_not_cross_sides() -> None:
    truth = np.radians(np.full(6, 30.0))
    points, valid = _capture({"L": truth, "R": truth}, _no_wrist_offset())
    valid[2, LABELS.index("RElbowOut")] = False
    left = elbow_flexion_series(points, valid, LABELS, "L", _no_wrist_offset())
    right = elbow_flexion_series(points, valid, LABELS, "R", _no_wrist_offset())
    assert np.isfinite(left).all()
    assert math.isnan(right[2]) and np.isfinite(np.delete(right, 2)).all()


def test_events_take_the_median_over_the_valid_window() -> None:
    truth = np.radians(np.array([10.0, 12.0, 14.0, 40.0, 50.0, 60.0, 70.0]))
    s = _no_wrist_offset()
    points, valid = _capture({"L": truth, "R": truth}, s)
    valid[1, LABELS.index("LWristTop")] = False
    result = elbow_flexion_at_events(
        points,
        valid,
        LABELS,
        {"address": 1, "impact": 5},
        lead_side="L",
        half_window_frames=1,
        settings=s,
    )
    assert result["address"].frames_used == 2
    assert result["address"].angle_rad == pytest.approx(np.radians(12.0))
    assert result["impact"].frames_used == 3
    assert result["impact"].angle_rad == pytest.approx(np.radians(60.0))
    assert result["impact"].side == "L"


def test_range_brackets_truth_when_the_wrist_offset_side_is_unknown() -> None:
    truth = np.radians(np.full(5, 25.0))
    s = ArmMarkerSettings()
    points, valid = _capture({"L": truth, "R": truth}, s)
    event = elbow_flexion_at_events(
        points, valid, LABELS, {"address": 2, "impact": 2}, settings=s
    )["address"]
    lo, hi = event.angle_range_rad
    assert lo <= event.angle_rad <= hi
    assert lo <= np.radians(25.0) <= hi
    assert lo >= 0.0 and hi <= math.pi


def test_receipt_rows_match_the_kinematic_fit_receipt_contract() -> None:
    truth = np.radians(np.full(3, 20.0))
    points, valid = _capture({"L": truth, "R": truth}, _no_wrist_offset())
    marker = elbow_flexion_at_events(
        points,
        valid,
        LABELS,
        {"address": 0, "impact": 2},
        settings=_no_wrist_offset(),
    )
    rows = elbow_flexion_receipt_rows(marker, {"address": 0.40, "impact": 0.30})
    assert set(rows) == {"address", "impact"}
    for event, model in (("address", 0.40), ("impact", 0.30)):
        row = rows[event]
        assert row["model_angle_rad"] == model
        assert row["angle_error_rad"] == pytest.approx(
            model - row["marker_derived_angle_rad"], abs=1e-12
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"events": {"address": 99, "impact": 0}}, "address"),
        ({"events": {"address": 0}}, "impact"),
        ({"lead_side": "X"}, "lead_side"),
        ({"half_window_frames": -1}, "half_window_frames"),
    ],
)
def test_event_preconditions(kwargs: dict, match: str) -> None:
    truth = np.radians(np.full(3, 20.0))
    points, valid = _capture({"L": truth, "R": truth})
    call = {"events": {"address": 0, "impact": 2}, **kwargs}
    with pytest.raises(ValueError, match=match):
        elbow_flexion_at_events(points, valid, LABELS, **call)


def test_event_window_without_valid_frames_is_refused() -> None:
    truth = np.radians(np.full(3, 20.0))
    points, valid = _capture({"L": truth, "R": truth})
    valid[:, LABELS.index("LElbowOut")] = False
    with pytest.raises(ValueError, match="no frame"):
        elbow_flexion_at_events(points, valid, LABELS, {"address": 0, "impact": 2})


def test_series_preconditions() -> None:
    truth = np.radians(np.full(3, 20.0))
    points, valid = _capture({"L": truth, "R": truth})
    with pytest.raises(ValueError, match="shape"):
        elbow_flexion_series(points[:, :5], valid, LABELS, "L")
    with pytest.raises(ValueError, match="lacks arm markers"):
        elbow_flexion_series(points, valid, ("A",) * 6, "L")


def test_receipt_rows_preconditions() -> None:
    truth = np.radians(np.full(3, 20.0))
    points, valid = _capture({"L": truth, "R": truth})
    marker = elbow_flexion_at_events(points, valid, LABELS, {"address": 0, "impact": 1})
    with pytest.raises(ValueError, match="impact"):
        elbow_flexion_receipt_rows(marker, {"address": 0.1})
    with pytest.raises(ValueError, match="address"):
        elbow_flexion_receipt_rows(marker, {"address": 4.0, "impact": 0.1})


def _swing_inputs():
    """Different lead and trail angles make a side swap observable."""
    truth = np.array([0.4, 0.5, 0.7, 0.9])
    settings = _no_wrist_offset()
    points, valid = _capture({"R": truth, "L": truth + 0.6}, settings)
    times = np.array([-0.1, 0.0, 0.12, 0.3])
    return {
        "time_s": times,
        "points_m": points,
        "valid": valid,
        "labels": LABELS,
        "before": ModelElbowTrace("R", times.copy(), truth + [0.3, 1.0, -0.4, 0.0]),
        "after": ModelElbowTrace("R", times.copy(), truth + [-0.1, 0.0, 0.2, 0.0]),
        "settings": settings,
    }


def test_whole_swing_pairs_both_runs_on_the_same_observed_frames() -> None:
    inputs = _swing_inputs()
    inputs["valid"][1, LABELS.index("RElbowOut")] = False
    inputs["valid"][2, LABELS.index("LWristTop")] = False
    report = compare_elbow_flexion(**inputs)

    assert report.side == "R"
    assert report.frames_used == 3
    assert [row.time_s for row in report.frames] == pytest.approx(inputs["time_s"])
    first, gap, third, last = report.frames
    assert first.marker_rad == pytest.approx(0.4)
    assert first.before_error_rad == pytest.approx(0.3)
    assert first.after_error_rad == pytest.approx(-0.1)
    assert gap.marker_rad is gap.before_error_rad is gap.after_error_rad is None
    assert (gap.before_rad, gap.after_rad) == pytest.approx((1.5, 0.5))
    assert third.before_error_rad == pytest.approx(-0.4)
    assert last.marker_rad == pytest.approx(0.9)
    assert report.before_rms_rad == pytest.approx(math.sqrt(0.25 / 3))
    assert report.after_rms_rad == pytest.approx(math.sqrt(0.05 / 3))


@pytest.mark.parametrize("run", ["before", "after"])
def test_whole_swing_refuses_a_time_shift_or_side_swap(run: str) -> None:
    inputs = _swing_inputs()
    trace = inputs[run]
    inputs[run] = ModelElbowTrace("R", trace.time_s + 0.001, trace.angle_rad)
    with pytest.raises(ValueError, match="time"):
        compare_elbow_flexion(**inputs)
    inputs[run] = ModelElbowTrace("L", trace.time_s, trace.angle_rad)
    with pytest.raises(ValueError, match="side"):
        compare_elbow_flexion(**inputs)


@pytest.mark.parametrize("bad", [math.inf, math.nan, -0.01, math.pi + 0.01])
def test_whole_swing_rejects_bad_model_angles_even_in_a_marker_gap(bad: float) -> None:
    inputs = _swing_inputs()
    inputs["valid"][0, :] = False
    inputs["after"].angle_rad[0] = bad
    with pytest.raises(ValueError, match="after"):
        compare_elbow_flexion(**inputs)


@pytest.mark.parametrize("bad", [0.0, -0.2, math.nan, math.inf])
def test_whole_swing_requires_finite_increasing_time(bad: float) -> None:
    inputs = _swing_inputs()
    for times in (inputs["time_s"], inputs["before"].time_s, inputs["after"].time_s):
        times[2] = bad
    with pytest.raises(ValueError, match="time"):
        compare_elbow_flexion(**inputs)


def test_whole_swing_refuses_missing_observations_and_unpaired_samples() -> None:
    inputs = _swing_inputs()
    inputs["valid"][:, LABELS.index("RShoulderTop")] = False
    with pytest.raises(ValueError, match="no valid"):
        compare_elbow_flexion(**inputs)
    inputs = _swing_inputs()
    inputs["before"] = ModelElbowTrace("R", inputs["time_s"], np.zeros((4, 1)))
    with pytest.raises(ValueError, match="before"):
        compare_elbow_flexion(**inputs)
    inputs = _swing_inputs()
    inputs["points_m"] = inputs["points_m"][:-1]
    inputs["valid"] = inputs["valid"][:-1]
    with pytest.raises(ValueError, match="frame"):
        compare_elbow_flexion(**inputs)


def test_whole_swing_never_silently_drops_a_corrupt_observation() -> None:
    inputs = _swing_inputs()
    inputs["points_m"][1, LABELS.index("RElbowOut"), 0] = math.nan
    with pytest.raises(ValueError, match="finite"):
        compare_elbow_flexion(**inputs)
    inputs["valid"][1, LABELS.index("RElbowOut")] = False
    assert compare_elbow_flexion(**inputs).frames_used == 3


def test_whole_swing_refuses_ambiguous_labels_and_non_boolean_masks() -> None:
    inputs = _swing_inputs()
    with pytest.raises(ValueError, match="unique"):
        compare_elbow_flexion(**{**inputs, "labels": (*LABELS[:-1], LABELS[0])})
    with pytest.raises(ValueError, match="boolean"):
        compare_elbow_flexion(**{**inputs, "valid": inputs["valid"].astype(int)})


def test_whole_swing_refuses_boolean_model_angles() -> None:
    inputs = _swing_inputs()
    inputs["after"] = ModelElbowTrace("R", inputs["time_s"], np.ones(4, dtype=bool))
    with pytest.raises(ValueError, match="after"):
        compare_elbow_flexion(**inputs)
