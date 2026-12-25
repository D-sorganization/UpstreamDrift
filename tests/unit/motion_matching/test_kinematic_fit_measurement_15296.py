"""Kinematic-fit receipt measured from two inverse-kinematics runs (Refs #15296).

The runs are synthetic error arrays, not evidence about any capture.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.kinematic_fit_measurement import (
    IkRun,
    build_kinematic_fit_receipt,
    load_ik_run,
    marker_rms_phase_rows,
    marker_rms_segment_rows,
)
from src.shared.python.motion_matching.kinematic_fit_receipt import (
    KinematicFitReceiptError,
    evaluate_kinematic_fit_receipt,
    load_kinematic_fit_tolerances,
)
from src.shared.python.motion_matching.marker_elbow_flexion import MarkerElbowFlexion

pytestmark = pytest.mark.unit

LABELS = ("HeadTop", "LElbowOut", "LWristTop")
FRAMES, ADDRESS, IMPACT = 10, 1, 6
MARKER_ELBOW = {
    event: MarkerElbowFlexion("L", frame, 0.20, (0.10, 0.30), 5)
    for event, frame in (("address", ADDRESS), ("impact", IMPACT))
}


def _run(address: float, downswing: float, follow: float) -> IkRun:
    """Errors constant per span; one marker is lost (NaN) in the last frame."""
    errors = np.full((FRAMES, len(LABELS)), follow)
    errors[: ADDRESS + 1] = address
    errors[ADDRESS + 1 : IMPACT + 1] = downswing
    valid = np.ones_like(errors, dtype=bool)
    errors[-1, 0], valid[-1, 0] = np.nan, False
    return IkRun(time_s=np.arange(FRAMES) / 360.0, errors_m=errors, valid=valid)


BEFORE = _run(0.016, 0.020, 0.024)
AFTER = _run(0.010, 0.012, 0.022)


def _receipt(before: IkRun = BEFORE, after: IkRun = AFTER, **kwargs: object) -> dict:
    options: dict = {
        "preset_id": "tour_average_driver",
        "labels": LABELS,
        "marker_elbow": MARKER_ELBOW,
        "model_elbow_rad": {"address": 0.25, "impact": 0.15},
    }
    return build_kinematic_fit_receipt(before, after, **(options | kwargs))


def test_phase_rows_cover_the_named_frames() -> None:
    rows = marker_rms_phase_rows(
        BEFORE, AFTER, address_frame=ADDRESS, impact_frame=IMPACT
    )
    assert {k: v["n_frames"] for k, v in rows.items()} == {
        "whole_swing": 10,
        "address": 1,
        "to_impact": 6,
    }
    assert rows["address"]["rms_before_m"] == pytest.approx(0.016)
    assert rows["to_impact"]["rms_after_m"] == pytest.approx(
        math.sqrt((0.010**2 + 5 * 0.012**2) / 6)
    )
    # 6 samples at address level, 15 to impact, 8 valid of 9 after impact.
    assert rows["whole_swing"]["rms_after_m"] == pytest.approx(
        math.sqrt((6 * 0.010**2 + 15 * 0.012**2 + 8 * 0.022**2) / 29)
    )


def test_segment_rows_report_each_marker_group_before_and_after() -> None:
    after = replace(AFTER, errors_m=AFTER.errors_m * np.array([1.0, 2.0, 2.0]))
    rows = marker_rms_segment_rows(BEFORE, after, LABELS)
    assert set(rows) == {"head", "left_arm"}
    assert rows["left_arm"]["rms_after_m"] == pytest.approx(
        2.0 * math.sqrt((2 * 0.010**2 + 5 * 0.012**2 + 3 * 0.022**2) / 10)
    )


def test_built_receipt_is_sealed_and_passes_the_gate() -> None:
    receipt = _receipt()
    verdict = evaluate_kinematic_fit_receipt(receipt, load_kinematic_fit_tolerances())
    assert verdict.passed and not verdict.forward_dynamics_qualified
    assert receipt["lead_elbow_flexion"]["impact"]["angle_error_rad"] == pytest.approx(
        -0.05
    )
    assert set(receipt["marker_rms_segments"]) == {"head", "left_arm"}


def test_build_refuses_a_fit_that_is_worse_or_bends_the_elbow() -> None:
    with pytest.raises(KinematicFitReceiptError, match="regression"):
        _receipt(before=AFTER, after=BEFORE)
    with pytest.raises(KinematicFitReceiptError, match="impact elbow tolerance"):
        _receipt(model_elbow_rad={"address": 0.25, "impact": 0.60})


def test_runs_must_cover_the_same_samples() -> None:
    fewer = AFTER.valid.copy()
    fewer[3, 1] = False
    with pytest.raises(ValueError, match="same frames and markers"):
        _receipt(after=replace(AFTER, valid=fewer))
    with pytest.raises(ValueError, match="same frames and markers"):
        _receipt(after=replace(AFTER, time_s=AFTER.time_s + 0.5))


def test_run_preconditions() -> None:
    bad = AFTER.errors_m.copy()
    bad[2, 1] = np.nan
    with pytest.raises(ValueError, match="finite and non-negative"):
        replace(AFTER, errors_m=bad)
    with pytest.raises(ValueError, match="shape"):
        replace(AFTER, valid=AFTER.valid[:, :2])
    with pytest.raises(ValueError, match="labels"):
        marker_rms_segment_rows(BEFORE, AFTER, LABELS[:2])
    for address, impact in ((6, 6), (-1, 6), (1, FRAMES)):
        with pytest.raises(ValueError, match="address_frame < impact_frame"):
            marker_rms_phase_rows(
                BEFORE, AFTER, address_frame=address, impact_frame=impact
            )


def test_phase_without_a_valid_marker_is_refused() -> None:
    valid = AFTER.valid.copy()
    valid[ADDRESS] = False
    with pytest.raises(ValueError, match="address has no valid marker"):
        marker_rms_phase_rows(
            replace(BEFORE, valid=valid),
            replace(AFTER, valid=valid),
            address_frame=ADDRESS,
            impact_frame=IMPACT,
        )


def test_loads_the_pipeline_trajectory_file(tmp_path: Path) -> None:
    path = tmp_path / "ik_trajectory.npz"
    np.savez(
        path, time_s=AFTER.time_s, errors_m=AFTER.errors_m, valid=AFTER.valid, q=0.0
    )
    np.testing.assert_array_equal(load_ik_run(path).errors_m, AFTER.errors_m)
    np.savez(path, time_s=AFTER.time_s)
    with pytest.raises(ValueError, match="errors_m"):
        load_ik_run(path)


@pytest.mark.parametrize("dtype", [bool, np.int64, np.uint8, np.float64])
def test_binary_mask_selects_the_same_markers_in_memory_and_on_disk(
    tmp_path: Path, dtype: type
) -> None:
    times = np.arange(2, dtype=np.float64)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]])
    mask: np.ndarray = np.eye(2, dtype=dtype)
    path = tmp_path / "ik_trajectory.npz"
    np.savez(path, time_s=times, errors_m=errors, valid=mask)

    direct = IkRun(times, errors, mask)
    archived = load_ik_run(path)
    assert direct.covers_same_samples(archived)
    for run in (direct, archived):
        assert run.rms_m() == pytest.approx(0.01)
        assert run.valid.dtype == np.bool_
        assert run.for_markers([0]).rms_m() == pytest.approx(0.01)


@pytest.mark.parametrize("from_file", [False, True], ids=["direct", "archive"])
@pytest.mark.parametrize("bad", [-1, 2, 0.5, np.nan, np.inf, "0", 1 + 0j])
def test_invalid_marker_mask_is_refused_before_indexing(
    tmp_path: Path, from_file: bool, bad: object
) -> None:
    mask = np.array([[1, bad], [0, 1]])
    times = np.arange(2, dtype=np.float64)
    errors = np.zeros((2, 2))
    path = tmp_path / "ik_trajectory.npz"
    if from_file:
        np.savez(path, time_s=times, errors_m=errors, valid=mask)
    with pytest.raises(ValueError, match="valid.*mask"):
        if from_file:
            load_ik_run(path)
        else:
            IkRun(times, errors, mask)
