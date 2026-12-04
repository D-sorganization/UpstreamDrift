"""Tests for the #16082 PR-C2 five-keyframe QC gate and EOD report package."""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

from src.shared.python.qc import (
    KEYFRAME_ORDER,
    REPORT_SCHEMA,
    CheckOutcome,
    KeyframeObservation,
    QcGateResult,
    QcStatus,
    QcTolerances,
    assemble_end_of_day_report,
    run_five_keyframe_qc,
    verify_package_sha256,
    write_report_package,
)
from src.shared.python.qc import KeyframeName as K

pytestmark = pytest.mark.unit

TOL = QcTolerances(
    grip_orientation_rad=1e-3, overlay_rmse_m=1e-3, arrow_min_screen_px=12.0
)
GREEN = {"net_force": 40.0, "torque": 25.0}
SHORT = {"net_force": 5.0, "torque": 25.0}
MISSING = {"net_force": 40.0}
GOOD = "a" * 64


def _observation(name: K) -> KeyframeObservation:
    return KeyframeObservation(
        name=name,
        dt_s=1 / 240,
        grip_gap_m=1e-4,
        weld_error_rad=5e-4,
        velocity_closure=0.0,
        accel_closure=0.0,
        overlay_present=True,
        overlay_rmse_m=2e-4,
        overlay_sync_s=1e-4,
        arrow_screen_px=GREEN,
        trace_timestamps_s=(0.0, 1 / 120, 2 / 120, 3 / 120),
        ball_speed_mps=65.0 if name is K.IMPACT else None,
        ball_spin_rpm=2400.0 if name is K.IMPACT else None,
        isp_valid=name is K.MID_DOWNSWING_ISP,
    )


def _five_frames() -> list[KeyframeObservation]:
    return [_observation(kf) for kf in KEYFRAME_ORDER]


def _mutate(keyframe: K, field: str, value: object) -> list[KeyframeObservation]:
    """Five frames with one field changed on one keyframe."""
    frames = _five_frames()
    index = KEYFRAME_ORDER.index(keyframe)
    frames[index] = dataclasses.replace(frames[index], **{field: value})
    return frames


def _outcome(result: QcGateResult, keyframe: K, check: str):
    for row in result.outcomes:
        if row.keyframe is keyframe and row.check == check:
            return row
    raise AssertionError(f"no outcome {keyframe}/{check}")


def test_all_green_certifies():
    result = run_five_keyframe_qc(_five_frames(), TOL)
    assert result.certifies
    assert len(result.outcomes) == 21
    assert all(o.status is QcStatus.PASS for o in result.outcomes)


@pytest.mark.parametrize(
    ("keyframe", "field", "value", "check"),
    [
        (K.TOP, "grip_gap_m", 6e-3, "grip"),
        (K.TOP, "weld_error_rad", 2e-3, "grip"),
        (K.TOP, "velocity_closure", 1e-8, "grip"),
        (K.TOP, "overlay_present", False, "overlay"),
        (K.TOP, "overlay_rmse_m", 5e-3, "overlay"),
        (K.TOP, "overlay_sync_s", 0.05, "overlay"),
        (K.TOP, "arrow_screen_px", MISSING, "arrows"),
        (K.TOP, "arrow_screen_px", SHORT, "arrows"),
        (K.TOP, "trace_timestamps_s", (0.0, 0.05), "trace"),
        (K.TOP, "trace_timestamps_s", (0.0, -0.01), "trace"),
        # Two-frame traces cannot tell a largest gap from a smallest one, so a
        # rewind or frozen frame hiding between valid neighbours needs >=3 gaps.
        (K.TOP, "trace_timestamps_s", (0.0, 0.005, 0.005, 0.010), "trace"),
        (K.TOP, "trace_timestamps_s", (0.0, 0.010, 0.005, 0.015), "trace"),
        (K.TOP, "dt_s", 1 / 30, "trace"),
        (K.IMPACT, "ball_speed_mps", 0.0, "impact"),
        (K.IMPACT, "ball_spin_rpm", math.inf, "impact"),
        (K.MID_DOWNSWING_ISP, "isp_valid", False, "isp"),
    ],
)
def test_single_defect_fails_only_its_check(keyframe, field, value, check):
    result = run_five_keyframe_qc(_mutate(keyframe, field, value), TOL)
    row = _outcome(result, keyframe, check)
    assert row.status is QcStatus.FAIL
    assert not result.certifies
    assert all(o.status is QcStatus.PASS for o in result.outcomes if o is not row)


# --- #16116: the trace budget vs float64 representation error ----------------

# ffprobe reports a 60 fps clip as k/60 s; the sequence itself is exact.
FPS60 = tuple(k / 60 for k in range(200))


def _top_frames(**fields: object) -> list[KeyframeObservation]:
    """Five green frames with several TOP fields replaced at once."""
    frames = _five_frames()
    index = KEYFRAME_ORDER.index(K.TOP)
    frames[index] = dataclasses.replace(frames[index], **fields)
    return frames


def _trace_row(**fields: object) -> CheckOutcome:
    return _outcome(run_five_keyframe_qc(_top_frames(**fields), TOL), K.TOP, "trace")


def test_exact_60fps_trace_is_not_a_spurious_break():
    """A 60 fps clip is continuous: 47 of its 199 float gaps land a few ulp
    above 1/60 by binary rounding alone and must not read as a dropped frame."""
    assert max(b - a for a, b in zip(FPS60, FPS60[1:], strict=False)) > 1 / 60
    assert _trace_row(trace_timestamps_s=FPS60, dt_s=1 / 60).status is QcStatus.PASS


def test_dropped_frame_still_breaks_the_trace():
    """The same clip with one sample missing is a real break, 1/60 s wide."""
    dropped = FPS60[:100] + FPS60[101:]
    assert _trace_row(trace_timestamps_s=dropped, dt_s=1 / 60).status is QcStatus.FAIL


@pytest.mark.parametrize(
    ("ulp_steps", "status"),
    [
        (0, QcStatus.PASS),
        (1, QcStatus.PASS),
        (2, QcStatus.PASS),
        (3, QcStatus.FAIL),
        (40, QcStatus.FAIL),
    ],
)
def test_allowance_is_two_ulp_and_nothing_more(ulp_steps, status):
    """The budget stays 1/60 s: only the representation error of the reported
    timestamps is forgiven, so a third ulp over it still fails the gate."""
    gap = 1 / 60
    for _ in range(ulp_steps):
        gap = math.nextafter(gap, math.inf)
    assert gap < 2 / 60  # well short of a dropped frame
    assert _trace_row(trace_timestamps_s=(0.0, gap), dt_s=1 / 60).status is status


def test_reported_dt_budget_stays_exact():
    """The allowance pays for differences this check computes itself, not for
    the declared nominal frame period, which keeps a hard 1/60 budget."""
    row = _trace_row(dt_s=math.nextafter(1 / 60, math.inf))
    assert row.status is QcStatus.FAIL
    assert "frame dt s" in row.detail


def test_missing_audit_and_unset_budget_statuses():
    frames = _mutate(K.ADDRESS, "grip_gap_m", None)
    row = _outcome(run_five_keyframe_qc(frames, TOL), K.ADDRESS, "grip")
    assert row.status is QcStatus.FAIL
    assert "not reported" in row.detail
    frames = _mutate(K.TOP, "weld_error_rad", 9.0)
    result = run_five_keyframe_qc(frames, QcTolerances())
    assert _outcome(result, K.TOP, "grip").status is QcStatus.UNCONFIGURED
    assert result.count(QcStatus.FAIL) == 0 and not result.certifies
    frames = _mutate(K.MID_DOWNSWING_ISP, "isp_valid", None)
    row = _outcome(run_five_keyframe_qc(frames, TOL), K.MID_DOWNSWING_ISP, "isp")
    assert row.status is QcStatus.UNCONFIGURED


@pytest.mark.parametrize(
    "frames",
    [
        [],
        _mutate(K.TOP, "name", K.ADDRESS),
        _five_frames() + [_observation(K.ADDRESS)],
    ],
    ids=["empty", "duplicated", "extra-frame"],
)
def test_bad_keyframe_sets_are_rejected(frames):
    with pytest.raises(ValueError, match="exactly one observation per keyframe"):
        run_five_keyframe_qc(frames, TOL)


def test_bad_tolerances_and_observations_are_rejected():
    with pytest.raises(ValueError, match="positive"):
        run_five_keyframe_qc(_five_frames(), QcTolerances(grip_position_m=0.0))
    with pytest.raises(TypeError):
        run_five_keyframe_qc(_five_frames(), None)
    with pytest.raises(TypeError):
        run_five_keyframe_qc([object()] * 5, TOL)


def _green_result() -> QcGateResult:
    return run_five_keyframe_qc(_five_frames(), TOL)


def _assemble(result: QcGateResult, **over: object) -> dict:
    base: dict = {
        "run_id": "r",
        "report_date": "2026-11-29",
        "model_id": "m",
        "evidence_sha256": {"a.png": GOOD},
    }
    base.update(over)
    return assemble_end_of_day_report(result, **base)


def test_report_certifies_with_digests():
    manifest = _assemble(_green_result())
    assert manifest["schema"] == REPORT_SCHEMA
    assert manifest["certified"] is True
    assert manifest["certification_blockers"] == []
    assert manifest["summary"]["pass"] == 21
    assert verify_package_sha256(manifest)
    assert not verify_package_sha256({**manifest, "model_id": "other"})


def test_report_not_certified_on_failure_or_missing_evidence():
    failing = run_five_keyframe_qc(_mutate(K.TOP, "grip_gap_m", 6e-3), TOL)
    manifest = _assemble(failing)
    assert manifest["certified"] is False
    assert any("failing" in b for b in manifest["certification_blockers"])
    no_evidence = _assemble(_green_result(), evidence_sha256={})
    assert no_evidence["certified"] is False
    assert any("evidence" in b for b in no_evidence["certification_blockers"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"run_id": ""},
        {"report_date": "29-11-2026"},
        {"evidence_sha256": {"a.png": "tooshort"}},
        {"evidence_sha256": {"": GOOD}},
    ],
    ids=["empty-run", "bad-date", "bad-digest", "empty-artifact"],
)
def test_report_preconditions(kwargs):
    with pytest.raises(ValueError):
        _assemble(_green_result(), **kwargs)


def test_write_report_package(tmp_path):
    manifest = _assemble(_green_result())
    json_path = write_report_package(manifest, tmp_path)
    assert json.loads(json_path.read_text(encoding="utf-8")) == manifest
    with pytest.raises(ValueError):
        write_report_package({**manifest, "model_id": "other"}, tmp_path)
