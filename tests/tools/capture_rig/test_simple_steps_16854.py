"""Simple mode Steps 2 and 3 logic (#16854): view assignment and calibration verdict.

Pure logic only: no Qt and no import from the Simple-mode shell (#16849).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from src.tools.capture_rig.simple_steps import (
    SETTINGS_PATH,
    CalibrationEvidence,
    CameraAssignment,
    CalibrationVerdict,
    SimpleStepsError,
    assignment_rows,
    duplicate_roles,
    load_simple_steps_settings,
    resolve_calibration_verdict,
    verdict_label,
    verdict_may_report_pass,
)

pytestmark = pytest.mark.unit

SETTINGS = load_simple_steps_settings()
UNAVAILABLE = SETTINGS.unavailable_text


def _raw() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    return raw


def _write(tmp_path: Path, raw: object) -> Path:
    path = tmp_path / "steps.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


# ---------------------------------------------------------------- settings


def test_settings_define_the_three_roles_and_literal_unavailable() -> None:
    assert set(SETTINGS.roles) == {"FO", "DTL", "OH"}
    assert SETTINGS.unavailable_text == "Unavailable"
    assert SETTINGS.auto_exposure_label == "Auto (may blur fast motion)"


def test_role_items_expose_configured_roles_in_order() -> None:
    items = SETTINGS.role_items()
    assert [key for key, _label in items] == ["FO", "DTL", "OH"]
    assert dict(items) == dict(SETTINGS.roles)


@pytest.mark.parametrize(
    "key",
    [
        "unavailable_text",
        "auto_exposure_label",
        "exposure_unit_label",
        "roles",
        "verdict_labels",
        "continue_for_preview_label",
        "continue_label",
        "choose_angle_text",
    ],
)
def test_missing_setting_names_file_and_field(tmp_path: Path, key: str) -> None:
    raw = _raw()
    del raw[key]
    with pytest.raises(SimpleStepsError, match=rf"steps.json.*{key}"):
        load_simple_steps_settings(_write(tmp_path, raw))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("unavailable_text", ""),
        ("unavailable_text", 5),
        ("roles", {}),
        ("roles", {"FO": ""}),
        ("roles", {"": "Face-on"}),
        ("verdict_labels", {"PASS": "x"}),
        ("auto_exposure_label", "  "),
        ("choose_angle_text", ""),
        ("continue_label", " "),
    ],
)
def test_bad_setting_value_is_rejected(tmp_path: Path, key: str, value: object) -> None:
    raw = _raw()
    raw[key] = value
    with pytest.raises(SimpleStepsError, match="steps.json"):
        load_simple_steps_settings(_write(tmp_path, raw))


def test_malformed_json_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "steps.json"
    path.write_text("{nope", encoding="utf-8")
    with pytest.raises(SimpleStepsError, match="steps.json.*not valid JSON"):
        load_simple_steps_settings(path)


def test_non_object_settings_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(SimpleStepsError, match="steps.json"):
        load_simple_steps_settings(_write(tmp_path, []))


# ---------------------------------------------------------------- Step 2 rows


def test_manual_exposure_row_uses_the_configured_unit() -> None:
    rows = assignment_rows(
        [CameraAssignment("cam0", "FO", auto_exposure=False, exposure=-6.0)], SETTINGS
    )
    assert rows[0].camera_id == "cam0"
    assert rows[0].role_label == SETTINGS.roles["FO"]
    assert rows[0].exposure_text == f"-6 {SETTINGS.exposure_unit_label}"


def test_auto_exposure_row_carries_the_motion_blur_warning_label() -> None:
    rows = assignment_rows(
        [CameraAssignment("cam0", "DTL", auto_exposure=True, exposure=None)], SETTINGS
    )
    assert rows[0].exposure_text == SETTINGS.auto_exposure_label


@pytest.mark.parametrize(
    ("auto", "exposure"),
    [(None, None), (False, None)],
)
def test_unknown_exposure_reading_is_the_string_unavailable(
    auto: bool | None, exposure: float | None
) -> None:
    rows = assignment_rows(
        [CameraAssignment("cam0", "OH", auto_exposure=auto, exposure=exposure)],
        SETTINGS,
    )
    assert rows[0].exposure_text == UNAVAILABLE


def test_unassigned_role_shows_unavailable_not_a_guess() -> None:
    rows = assignment_rows(
        [CameraAssignment("cam0", None, auto_exposure=True, exposure=None)], SETTINGS
    )
    assert rows[0].role_label == UNAVAILABLE


def test_rows_preserve_camera_order() -> None:
    cams = [CameraAssignment(f"cam{i}", "FO", None, None) for i in (2, 0, 1)]
    assert [r.camera_id for r in assignment_rows(cams, SETTINGS)] == [
        "cam2",
        "cam0",
        "cam1",
    ]


@pytest.mark.parametrize(
    "camera",
    [
        CameraAssignment("cam0", "SIDE", None, None),
        CameraAssignment("", "FO", None, None),
        CameraAssignment("cam0", "FO", None, math.nan),
        CameraAssignment("cam0", "FO", None, math.inf),
        CameraAssignment("cam0", "FO", None, True),  # type: ignore[arg-type]
        CameraAssignment("cam0", "FO", None, "5"),  # type: ignore[arg-type]
        CameraAssignment("cam0", "FO", 1, None),  # type: ignore[arg-type]
        CameraAssignment(7, "FO", None, None),  # type: ignore[arg-type]
    ],
)
def test_bad_assignment_is_rejected(camera: CameraAssignment) -> None:
    with pytest.raises(SimpleStepsError):
        assignment_rows([camera], SETTINGS)


def test_auto_exposure_with_a_manual_value_is_contradictory() -> None:
    with pytest.raises(SimpleStepsError, match="auto"):
        assignment_rows([CameraAssignment("cam0", "FO", True, -6.0)], SETTINGS)


def test_rows_input_must_be_a_sequence_of_assignments() -> None:
    with pytest.raises(SimpleStepsError):
        assignment_rows("cam0", SETTINGS)  # type: ignore[arg-type]
    with pytest.raises(SimpleStepsError):
        assignment_rows([object()], SETTINGS)  # type: ignore[list-item]


def test_duplicate_roles_are_reported_not_raised() -> None:
    cams = [
        CameraAssignment("a", "FO", None, None),
        CameraAssignment("b", "FO", None, None),
        CameraAssignment("c", "DTL", None, None),
        CameraAssignment("d", None, None, None),
        CameraAssignment("e", None, None, None),
    ]
    assert duplicate_roles(cams) == {"FO": ("a", "b")}


# ---------------------------------------------------------------- Step 3


def test_a_calibration_that_is_only_a_preview_can_never_pass() -> None:
    for passed in (True, False, None):
        evidence = CalibrationEvidence(is_preview=True, passed=passed)
        verdict = resolve_calibration_verdict(evidence)
        assert verdict is CalibrationVerdict.PREVIEW_ONLY
        assert not verdict_may_report_pass(verdict)


def test_a_preview_with_a_passing_flag_and_tiny_error_is_still_preview_only() -> None:
    evidence = CalibrationEvidence(
        is_preview=True, passed=True, reprojection_error_px=0.0
    )
    assert resolve_calibration_verdict(evidence) is CalibrationVerdict.PREVIEW_ONLY


def test_missing_calibration_is_preview_only() -> None:
    assert resolve_calibration_verdict(None) is CalibrationVerdict.PREVIEW_ONLY


def test_unknown_pass_state_is_preview_only_not_pass() -> None:
    evidence = CalibrationEvidence(is_preview=False, passed=None)
    assert resolve_calibration_verdict(evidence) is CalibrationVerdict.PREVIEW_ONLY


def test_a_real_passing_calibration_passes() -> None:
    verdict = resolve_calibration_verdict(
        CalibrationEvidence(is_preview=False, passed=True)
    )
    assert verdict is CalibrationVerdict.PASS
    assert verdict_may_report_pass(verdict)


def test_a_real_failing_calibration_fails() -> None:
    verdict = resolve_calibration_verdict(
        CalibrationEvidence(is_preview=False, passed=False)
    )
    assert verdict is CalibrationVerdict.FAIL
    assert not verdict_may_report_pass(verdict)


@pytest.mark.parametrize(
    "bad",
    [
        {"is_preview": 1, "passed": True},
        {"is_preview": False, "passed": "yes"},
        {"is_preview": False, "passed": True, "reprojection_error_px": math.nan},
        {"is_preview": False, "passed": True, "reprojection_error_px": -1.0},
        {"is_preview": False, "passed": True, "reprojection_error_px": True},
    ],
)
def test_bad_evidence_is_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(SimpleStepsError):
        resolve_calibration_verdict(CalibrationEvidence(**bad))


def test_non_evidence_input_is_rejected() -> None:
    with pytest.raises(SimpleStepsError):
        resolve_calibration_verdict({"is_preview": True})  # type: ignore[arg-type]


def test_verdict_label_comes_from_settings_and_preview_never_reads_as_calibrated() -> (
    None
):
    labels = {v: verdict_label(v, SETTINGS) for v in CalibrationVerdict}
    assert len(set(labels.values())) == len(CalibrationVerdict)
    preview = labels[CalibrationVerdict.PREVIEW_ONLY]
    assert preview == SETTINGS.verdict_labels["PREVIEW_ONLY"]
    assert "preview" in preview.lower()
    assert preview != labels[CalibrationVerdict.PASS]


def test_verdict_label_rejects_a_non_verdict() -> None:
    with pytest.raises(SimpleStepsError):
        verdict_label("PASS", SETTINGS)  # type: ignore[arg-type]
    with pytest.raises(SimpleStepsError):
        verdict_may_report_pass("PASS")  # type: ignore[arg-type]


def test_verdict_labels_must_be_distinct(tmp_path: Path) -> None:
    raw = _raw()
    raw["verdict_labels"]["PREVIEW_ONLY"] = raw["verdict_labels"]["PASS"]
    with pytest.raises(SimpleStepsError, match="distinct"):
        load_simple_steps_settings(_write(tmp_path, raw))
