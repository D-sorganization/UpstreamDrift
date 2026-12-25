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


@pytest.mark.parametrize("address,impact", [("L", "R"), ("R", "L"), ("X", "X")])
def test_receipt_requires_one_recognized_lead_arm(address: str, impact: str) -> None:
    marker = {
        "address": replace(MARKER_ELBOW["address"], side=address),
        "impact": replace(MARKER_ELBOW["impact"], side=impact),
    }
    with pytest.raises(ValueError, match="same lead arm"):
        _receipt(marker_elbow=marker)


@pytest.mark.parametrize("event", ["address", "impact"])
@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_receipt_requires_observed_elbow_events(event: str, count: int) -> None:
    marker = dict(MARKER_ELBOW)
    marker[event] = replace(marker[event], frames_used=count)
    with pytest.raises(ValueError, match=rf"{event}.*frames_used"):
        _receipt(marker_elbow=marker)


@pytest.mark.parametrize("side", ["L", "R"])
def test_either_lead_arm_can_supply_both_observed_events(side: str) -> None:
    marker = {
        event: replace(row, side=side, frames_used=1)
        for event, row in MARKER_ELBOW.items()
    }
    assert _receipt(marker_elbow=marker) == _receipt()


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


_SYNTHETIC_TIME_2X2 = np.array([0.0, 1.0 / 360.0], dtype=float)
_SYNTHETIC_ERRORS_2X2 = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
_EXPECTED_IDENTITY_MASK = np.eye(2, dtype=bool)


@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(np.eye(2, dtype=bool), id="bool"),
        pytest.param(np.eye(2, dtype=int), id="int"),
        pytest.param(np.eye(2, dtype=np.int8), id="int8"),
        pytest.param(np.eye(2, dtype=np.uint8), id="uint8"),
        pytest.param(np.eye(2, dtype=np.float64), id="float64"),
        pytest.param(
            np.array([[1.0, -0.0], [-0.0, 1.0]], dtype=np.float32),
            id="float32_neg_zero",
        ),
    ],
)
def test_boolean_and_binary_numeric_masks_agree_across_direct_and_archive(
    tmp_path: Path, mask: np.ndarray
) -> None:
    direct = IkRun(
        time_s=_SYNTHETIC_TIME_2X2,
        errors_m=_SYNTHETIC_ERRORS_2X2,
        valid=mask,
    )
    archive_path = tmp_path / "binary_mask.npz"
    np.savez(
        archive_path,
        time_s=_SYNTHETIC_TIME_2X2,
        errors_m=_SYNTHETIC_ERRORS_2X2,
        valid=mask,
    )
    loaded = load_ik_run(archive_path)

    for run in (direct, loaded):
        assert run.valid.dtype == np.bool_
        np.testing.assert_array_equal(run.valid, _EXPECTED_IDENTITY_MASK)
        assert run.rms_m() == pytest.approx(0.01)

    assert direct.covers_same_samples(loaded)
    assert loaded.covers_same_samples(direct)


def test_excluded_samples_stay_excluded_in_direct_and_archive_runs(
    tmp_path: Path,
) -> None:
    int_mask = np.eye(2, dtype=int)
    errors_with_bad_excluded = np.array([[0.01, np.nan], [-5.0, 0.01]], dtype=float)
    direct = IkRun(
        time_s=_SYNTHETIC_TIME_2X2,
        errors_m=errors_with_bad_excluded,
        valid=int_mask,
    )
    archive_path = tmp_path / "excluded_bad.npz"
    np.savez(
        archive_path,
        time_s=_SYNTHETIC_TIME_2X2,
        errors_m=errors_with_bad_excluded,
        valid=int_mask,
    )
    loaded = load_ik_run(archive_path)

    assert direct.rms_m() == pytest.approx(0.01)
    assert loaded.rms_m() == pytest.approx(0.01)
    assert direct.covers_same_samples(loaded)


def test_binary_numeric_mask_excludes_off_diagonal_errors_in_receipt_and_rows(
    tmp_path: Path,
) -> None:
    before_errors = np.array([[0.015, 0.30], [0.30, 0.015]], dtype=float)
    after_errors = np.array([[0.010, 0.30], [0.30, 0.010]], dtype=float)
    mask_int = np.eye(2, dtype=int)
    mask_float = np.eye(2, dtype=float)

    before_direct = IkRun(
        time_s=_SYNTHETIC_TIME_2X2, errors_m=before_errors, valid=mask_int
    )
    after_path = tmp_path / "after_binary.npz"
    np.savez(
        after_path,
        time_s=_SYNTHETIC_TIME_2X2,
        errors_m=after_errors,
        valid=mask_float,
    )
    after_loaded = load_ik_run(after_path)

    phase_rows = marker_rms_phase_rows(
        before_direct, after_loaded, address_frame=0, impact_frame=1
    )
    assert phase_rows["address"]["rms_before_m"] == pytest.approx(0.015)
    assert phase_rows["address"]["rms_after_m"] == pytest.approx(0.010)
    assert phase_rows["to_impact"]["rms_before_m"] == pytest.approx(0.015)
    assert phase_rows["to_impact"]["rms_after_m"] == pytest.approx(0.010)
    assert phase_rows["whole_swing"]["rms_before_m"] == pytest.approx(0.015)
    assert phase_rows["whole_swing"]["rms_after_m"] == pytest.approx(0.010)

    segment_rows = marker_rms_segment_rows(
        before_direct, after_loaded, ("HeadTop", "LElbowOut")
    )
    assert segment_rows["head"]["rms_after_m"] == pytest.approx(0.010)
    assert segment_rows["left_arm"]["rms_after_m"] == pytest.approx(0.010)

    marker_elbow = {
        "address": MarkerElbowFlexion("L", 0, 0.20, (0.10, 0.30), 1),
        "impact": MarkerElbowFlexion("L", 1, 0.20, (0.10, 0.30), 1),
    }
    receipt = build_kinematic_fit_receipt(
        before_direct,
        after_loaded,
        preset_id="tour_average_driver",
        labels=("HeadTop", "LElbowOut"),
        marker_elbow=marker_elbow,
        model_elbow_rad={"address": 0.20, "impact": 0.20},
    )
    verdict = evaluate_kinematic_fit_receipt(receipt, load_kinematic_fit_tolerances())
    assert verdict.passed and not verdict.forward_dynamics_qualified
    assert verdict.max_rms_after_m == pytest.approx(0.010)


@pytest.mark.parametrize(
    "bad_mask",
    [
        pytest.param(np.array([[1.0, np.nan], [0.0, 1.0]]), id="nan"),
        pytest.param(np.array([[1.0, np.inf], [0.0, 1.0]]), id="pos_inf"),
        pytest.param(np.array([[1.0, -np.inf], [0.0, 1.0]]), id="neg_inf"),
        pytest.param(np.array([[1.0, 0.5], [0.0, 1.0]]), id="fractional_float"),
        pytest.param(np.array([[1, -1], [0, 1]], dtype=int), id="negative_sentinel"),
        pytest.param(np.array([[1, 2], [0, 1]], dtype=int), id="int_sentinel_2"),
        pytest.param(
            np.array([[1, 255], [0, 1]], dtype=np.uint8), id="uint8_sentinel_255"
        ),
        pytest.param(np.array([["1", "0"], ["0", "1"]]), id="numeric_strings"),
        pytest.param(np.array([["false", ""], ["", "false"]]), id="nonempty_strings"),
        pytest.param(np.array([[b"1", b""], [b"", b"1"]]), id="bytes_strings"),
        pytest.param(
            np.array([[1 + 0j, 0 + 0j], [0 + 0j, 1 + 0j]]), id="complex_binary"
        ),
    ],
)
def test_nonbinary_and_nonnumeric_masks_rejected_for_direct_and_archive(
    tmp_path: Path, bad_mask: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="valid mask"):
        IkRun(
            time_s=_SYNTHETIC_TIME_2X2,
            errors_m=_SYNTHETIC_ERRORS_2X2,
            valid=bad_mask,
        )

    archive_path = tmp_path / "invalid_mask.npz"
    np.savez(
        archive_path,
        time_s=_SYNTHETIC_TIME_2X2,
        errors_m=_SYNTHETIC_ERRORS_2X2,
        valid=bad_mask,
    )
    with pytest.raises(ValueError, match="valid mask"):
        load_ik_run(archive_path)


def test_direct_rejects_object_and_masked_arrays_and_copies_mask() -> None:
    for bad_mask in (
        np.array([[True, False], [False, True]], dtype=object),
        np.array([[True, ""], [False, True]], dtype=object),
        np.array([[1, None], [0, 1]], dtype=object),
        np.ma.array([[1, 0], [0, 1]], mask=[[False, True], [False, False]]),
    ):
        with pytest.raises(ValueError, match="valid mask"):
            IkRun(
                time_s=_SYNTHETIC_TIME_2X2,
                errors_m=_SYNTHETIC_ERRORS_2X2,
                valid=bad_mask,
            )

    source_mask = np.eye(2, dtype=bool)
    run = IkRun(
        time_s=_SYNTHETIC_TIME_2X2,
        errors_m=_SYNTHETIC_ERRORS_2X2,
        valid=source_mask,
    )
    source_mask[0, 1] = True
    assert not run.valid[0, 1]
    assert run.rms_m() == pytest.approx(0.01)


def test_nonbinary_mask_rejected_before_indexing_even_when_in_bounds() -> None:
    time_s = np.array([0.0, 1.0, 2.0], dtype=float)
    errors_m = np.full((3, 2), 0.01, dtype=float)
    sentinel_mask = np.array([[1, 2], [0, 1], [1, 0]], dtype=int)
    with pytest.raises(ValueError, match="valid mask"):
        IkRun(time_s=time_s, errors_m=errors_m, valid=sentinel_mask)
