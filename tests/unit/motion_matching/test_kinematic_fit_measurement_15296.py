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
    select_valid_errors,
    validate_marker_mask,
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


def _save_run_npz(
    path: Path, time_s: np.ndarray, errors_m: np.ndarray, valid: object
) -> Path:
    np.savez(path, time_s=time_s, errors_m=errors_m, valid=valid)
    return path


def _direct_run(time_s: np.ndarray, errors_m: np.ndarray, valid: object) -> IkRun:
    return IkRun(time_s=time_s, errors_m=errors_m, valid=valid)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "mask",
    [
        np.eye(2, dtype=int),
        np.eye(2, dtype=np.int32),
        np.eye(2, dtype=np.uint8),
        np.eye(2, dtype=float),
        np.eye(2, dtype=np.float32),
        np.eye(2, dtype=bool),
    ],
    ids=["int64", "int32", "uint8", "float64", "float32", "bool"],
)
def test_identity_mask_used_as_mask_not_indices(mask: np.ndarray) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
    run = _direct_run(time_s, errors, mask)
    assert run.valid.dtype == np.bool_
    np.testing.assert_array_equal(run.valid, np.eye(2, dtype=bool))
    selected = run.valid_errors()
    assert selected.shape == (2,)
    assert int(run.valid.sum()) == 2
    np.testing.assert_allclose(selected, [0.01, 0.01], rtol=0.0, atol=0.0)
    assert run.rms_m() == pytest.approx(0.01, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "mask",
    [
        np.eye(2, dtype=int),
        np.eye(2, dtype=float),
        np.eye(2, dtype=bool),
    ],
    ids=["int_01", "float_01", "bool"],
)
def test_direct_archive_parity(tmp_path: Path, mask: np.ndarray) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
    direct = _direct_run(time_s, errors, mask)
    loaded = load_ik_run(_save_run_npz(tmp_path / "parity.npz", time_s, errors, mask))
    assert direct.valid.dtype == np.bool_
    assert loaded.valid.dtype == np.bool_
    assert direct.covers_same_samples(loaded)
    assert loaded.covers_same_samples(direct)
    np.testing.assert_array_equal(direct.valid, loaded.valid)
    direct_selected = direct.valid_errors()
    loaded_selected = loaded.valid_errors()
    assert direct_selected.shape == loaded_selected.shape == (2,)
    np.testing.assert_allclose(direct_selected, loaded_selected, rtol=0.0, atol=0.0)
    assert direct.rms_m() == pytest.approx(loaded.rms_m(), rel=1e-12, abs=0.0)
    assert direct.rms_m() == pytest.approx(0.01, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "mask_dtype", [bool, int, float], ids=["bool", "int_01", "float_01"]
)
def test_excluded_sample_stays_excluded(tmp_path: Path, mask_dtype: type) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    base_errors = np.array([[0.01, 0.30], [0.02, 0.03]], dtype=float)
    perturbed_errors = np.array([[0.01, 99.0], [0.02, 0.03]], dtype=float)
    nan_excluded_errors = np.array([[0.01, np.nan], [0.02, 0.03]], dtype=float)
    mask = np.array([[1, 0], [1, 1]], dtype=mask_dtype)
    expected_rms = math.sqrt((0.01**2 + 0.02**2 + 0.03**2) / 3.0)

    for idx, errs in enumerate((base_errors, perturbed_errors, nan_excluded_errors)):
        direct = _direct_run(time_s, errs, mask)
        loaded = load_ik_run(
            _save_run_npz(tmp_path / f"excluded_{idx}.npz", time_s, errs, mask)
        )
        for run in (direct, loaded):
            selected = run.errors_m[run.valid]
            assert selected.shape == (3,)
            assert run.rms_m() == pytest.approx(expected_rms, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "mask_dtype", [bool, int, float], ids=["bool", "int_01", "float_01"]
)
def test_all_true_mask_matches_hand_computed_rms(
    tmp_path: Path, mask_dtype: type
) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    errors = np.array([[0.01, 0.02], [0.03, 0.04]], dtype=float)
    mask = np.ones((2, 2), dtype=mask_dtype)
    expected_rms = math.sqrt((0.01**2 + 0.02**2 + 0.03**2 + 0.04**2) / 4.0)

    direct = _direct_run(time_s, errors, mask)
    loaded = load_ik_run(_save_run_npz(tmp_path / "all_true.npz", time_s, errors, mask))
    for run in (direct, loaded):
        assert run.errors_m[run.valid].shape == (4,)
        assert run.rms_m() == pytest.approx(expected_rms, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.array([[2, 0], [0, 1]], dtype=int),
        np.array([[-1, 0], [0, 1]], dtype=int),
        np.array([[999, 0], [0, 1]], dtype=int),
        np.array([[0.5, 0.0], [0.0, 1.0]], dtype=float),
        np.array([[2.0, 0.0], [0.0, 1.0]], dtype=float),
        np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=float),
    ],
    ids=["int_2", "int_neg1", "int_999", "float_half", "float_2", "float_neg1"],
)
def test_nonbinary_mask_refused(tmp_path: Path, bad_mask: np.ndarray) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
    with pytest.raises(ValueError):
        _direct_run(time_s, errors, bad_mask)
    path = _save_run_npz(tmp_path / "nonbinary.npz", time_s, errors, bad_mask)
    with pytest.raises(ValueError):
        load_ik_run(path)


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.array([[np.nan, 0.0], [0.0, 1.0]], dtype=float),
        np.array([[np.inf, 0.0], [0.0, 1.0]], dtype=float),
        np.array([[-np.inf, 0.0], [0.0, 1.0]], dtype=float),
    ],
    ids=["nan", "pos_inf", "neg_inf"],
)
def test_nan_and_inf_mask_refused(tmp_path: Path, bad_mask: np.ndarray) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
    with pytest.raises(ValueError):
        _direct_run(time_s, errors, bad_mask)
    path = _save_run_npz(tmp_path / "nonfinite.npz", time_s, errors, bad_mask)
    with pytest.raises(ValueError):
        load_ik_run(path)


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.array([["yes", ""], ["", "no"]]),
        np.array([["1", "0"], ["0", "1"]]),
        np.array([["false", "false"], ["false", "true"]]),
        np.array([[b"1", b""], [b"", b"1"]]),
        np.array([[1.0 + 0.0j, 0.0j], [0.0j, 1.0 + 0.0j]]),
    ],
    ids=["nonempty_str", "digit_str", "bool_word_str", "bytes", "complex"],
)
def test_string_and_nonnumeric_mask_refused(
    tmp_path: Path, bad_mask: np.ndarray
) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
    with pytest.raises(ValueError):
        _direct_run(time_s, errors, bad_mask)
    path = _save_run_npz(tmp_path / "nonnumeric.npz", time_s, errors, bad_mask)
    with pytest.raises(ValueError):
        load_ik_run(path)


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.array([[True, "yes"], [False, True]], dtype=object),
        np.array([[1, None], [0, 1]], dtype=object),
    ],
    ids=["object_mixed_str", "object_none"],
)
def test_object_mask_refused_direct(bad_mask: np.ndarray) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
    with pytest.raises(ValueError):
        _direct_run(time_s, errors, bad_mask)


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.ones((2, 3), dtype=bool),
        np.ones((1, 2), dtype=bool),
        np.ones((4,), dtype=bool),
        np.ones((2, 2, 1), dtype=bool),
        np.empty((0, 0), dtype=bool),
        np.zeros((2, 2), dtype=bool),
        np.zeros((2, 2), dtype=int),
        np.zeros((2, 2), dtype=float),
    ],
    ids=[
        "wrong_cols",
        "wrong_rows",
        "ndim_1",
        "ndim_3",
        "empty",
        "all_false_bool",
        "all_false_int",
        "all_false_float",
    ],
)
def test_wrong_shape_empty_and_all_false_refused(
    tmp_path: Path, bad_mask: np.ndarray
) -> None:
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
    with pytest.raises(ValueError):
        _direct_run(time_s, errors, bad_mask)
    path = _save_run_npz(tmp_path / "shape_or_empty.npz", time_s, errors, bad_mask)
    with pytest.raises(ValueError):
        load_ik_run(path)


def test_empty_run_arrays_refused(tmp_path: Path) -> None:
    time_s = np.empty((0,), dtype=float)
    errors = np.empty((0, 0), dtype=float)
    valid = np.empty((0, 0), dtype=bool)
    with pytest.raises(ValueError):
        _direct_run(time_s, errors, valid)
    path = _save_run_npz(tmp_path / "empty_run.npz", time_s, errors, valid)
    with pytest.raises(ValueError):
        load_ik_run(path)


def test_receipt_schema_unchanged_and_forged_receipt_rejected(tmp_path: Path) -> None:
    expected_keys = {
        "schema_version",
        "issue_ref",
        "preset_id",
        "coordinate_frame",
        "units",
        "contains_raw_capture",
        "qualification_scope",
        "lead_elbow_flexion",
        "marker_rms_phases",
        "marker_rms_segments",
        "receipt_sha256",
    }
    bool_receipt = _receipt()
    assert set(bool_receipt) == expected_keys

    before_int = _direct_run(BEFORE.time_s, BEFORE.errors_m, BEFORE.valid.astype(int))
    after_int = _direct_run(AFTER.time_s, AFTER.errors_m, AFTER.valid.astype(int))
    int_receipt = _receipt(before=before_int, after=after_int)

    before_loaded = load_ik_run(
        _save_run_npz(
            tmp_path / "before.npz",
            BEFORE.time_s,
            BEFORE.errors_m,
            BEFORE.valid.astype(int),
        )
    )
    after_loaded = load_ik_run(
        _save_run_npz(
            tmp_path / "after.npz",
            AFTER.time_s,
            AFTER.errors_m,
            AFTER.valid.astype(int),
        )
    )
    loaded_receipt = _receipt(before=before_loaded, after=after_loaded)

    assert int_receipt == bool_receipt
    assert loaded_receipt == bool_receipt

    tolerances = load_kinematic_fit_tolerances()
    verdict = evaluate_kinematic_fit_receipt(loaded_receipt, tolerances)
    assert verdict.passed and not verdict.forward_dynamics_qualified

    forged = dict(loaded_receipt)
    forged["marker_rms_phases"] = {
        **loaded_receipt["marker_rms_phases"],
        "whole_swing": {
            **loaded_receipt["marker_rms_phases"]["whole_swing"],
            "rms_after_m": 0.0001,
        },
    }
    with pytest.raises(KinematicFitReceiptError, match="receipt_sha256 mismatch"):
        evaluate_kinematic_fit_receipt(forged, tolerances)


def test_mask_contract_helpers_and_dbc_guards() -> None:
    raw = np.eye(2, dtype=bool)
    errors = np.array([[0.01, 0.30], [0.30, 0.01]], dtype=float)
    time_s = np.array([0.0, 1.0 / 360.0], dtype=float)

    mask = validate_marker_mask(np.eye(2, dtype=int), expected_shape=(2, 2))
    assert mask.dtype == np.bool_
    np.testing.assert_allclose(
        select_valid_errors(errors, np.eye(2, dtype=int)),
        [0.01, 0.01],
        rtol=0.0,
        atol=0.0,
    )

    run = IkRun(time_s=time_s, errors_m=errors, valid=raw)
    raw[0, 1] = True
    assert bool(run.valid[0, 1]) is False

    partial_valid = np.array([[False, False], [True, False]], dtype=bool)
    partial_run = IkRun(time_s=time_s, errors_m=errors, valid=partial_valid)
    with pytest.raises(ValueError, match="no valid marker sample"):
        partial_run.rms_m(slice(0, 1))

    with pytest.raises(ValueError, match="real numeric"):
        _direct_run(time_s, np.ones((2, 2), dtype=bool), np.eye(2, dtype=bool))
    with pytest.raises(ValueError, match="real numeric"):
        _direct_run(np.array([False, True]), errors, np.eye(2, dtype=bool))
    with pytest.raises(ValueError, match="finite"):
        _direct_run(np.array([0.0, np.nan]), errors, np.eye(2, dtype=bool))
    with pytest.raises(ValueError, match="integers"):
        marker_rms_phase_rows(BEFORE, AFTER, address_frame=False, impact_frame=IMPACT)
    with pytest.raises(ValueError, match="integers"):
        marker_rms_phase_rows(BEFORE, AFTER, address_frame=ADDRESS, impact_frame=True)
