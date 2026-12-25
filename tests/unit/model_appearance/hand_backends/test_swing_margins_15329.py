"""Real swing-refit trail wrist and elbow margin extraction and gate audit (#15329)."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, cast

import pytest

from src.shared.python.model_appearance.hand_backends.qa import load_hand_visual_quality
from src.shared.python.model_appearance.hand_backends.swing_margins import (
    SwingMarginAudit,
    audit_swing_refit_margins,
    extract_phase_margin_sample,
    extract_swing_margin_samples,
    load_swing_refit_report,
)
from src.shared.python.model_appearance.hand_backends.wrist_blend_gate import (
    SwingPhaseMarginSample,
    WristBlendGateConfig,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SWING_REFIT_REPORT = (
    _REPO_ROOT
    / "docs"
    / "development"
    / "full_body_models"
    / "evidence"
    / "hands_on_club"
    / "swing_refit_report.json"
)
_Q = cast(dict[str, Any], load_hand_visual_quality())
_GATE = WristBlendGateConfig.from_mapping(_Q["blended_wrist_gate_15329"])


@dataclasses.dataclass(frozen=True)
class _FakeSwingFrame:
    """Minimal structural twin of ``skinned_swing_refit.SwingFrame``."""

    elbow_flexion_deg: dict[str, float]
    joint_limit_margin_deg: dict[str, float]


def _passing_events(*, handedness: str = "right") -> dict[str, dict[str, Any]]:
    prefix = "R" if handedness == "right" else "L"
    other = "L" if prefix == "R" else "R"
    return {
        "address": {
            "elbow_flexion_deg": {"lead": 30.0, "trail": 55.0},
            "joint_limit_margin_deg": {
                f"{other}EInput": 36.0,
                f"{other}WInputX": 24.0,
                f"{other}WInputY": 10.0,
                f"{prefix}EInput": 60.0,
                f"{prefix}WInputX": 12.0,
                f"{prefix}WInputY": 34.0,
            },
        },
        "top": {
            "elbow_flexion_deg": {"lead": 62.0, "trail": 113.0},
            "joint_limit_margin_deg": {
                f"{other}EInput": 67.0,
                f"{other}WInputX": 30.0,
                f"{other}WInputY": 65.0,
                f"{prefix}EInput": 36.0,
                f"{prefix}WInputX": 26.0,
                f"{prefix}WInputY": 42.0,
            },
        },
        "impact": {
            "elbow_flexion_deg": {"lead": 5.0, "trail": 60.0},
            "joint_limit_margin_deg": {
                f"{other}EInput": 10.0,
                f"{other}WInputX": 8.0,
                f"{other}WInputY": 15.0,
                f"{prefix}EInput": 65.0,
                f"{prefix}WInputX": 9.5,
                f"{prefix}WInputY": 61.0,
            },
        },
        "finish": {
            "elbow_flexion_deg": {"lead": 86.0, "trail": 49.0},
            "joint_limit_margin_deg": {
                f"{other}EInput": 63.0,
                f"{other}WInputX": 4.0,
                f"{other}WInputY": 52.0,
                f"{prefix}EInput": 54.0,
                f"{prefix}WInputX": 17.5,
                f"{prefix}WInputY": 35.0,
            },
        },
    }


def test_extracts_right_and_left_handed_phase_margins_from_reports_and_frames() -> None:
    right_report = {
        "bundle_sha256": "abc123",
        "events": _passing_events(handedness="right"),
    }
    audit_r = audit_swing_refit_margins(right_report, _GATE, handedness="right")
    assert isinstance(audit_r, SwingMarginAudit)
    assert audit_r.passed is True
    assert audit_r.handedness == "right"
    assert audit_r.bundle_sha256 == "abc123"
    assert audit_r.report is not None
    assert audit_r.failure_reason is None
    assert [s.phase for s in audit_r.samples] == list(_GATE.swing_phases)
    assert audit_r.sample_for("impact") == SwingPhaseMarginSample(
        phase="impact",
        trail_wrist_margin_deg=9.5,
        trail_elbow_margin_deg=65.0,
        trail_elbow_flexion_deg=60.0,
    )
    assert audit_r.worst_wrist_margin_deg() == pytest.approx(9.5)
    assert audit_r.worst_elbow_margin_deg() == pytest.approx(36.0)
    assert audit_r.min_elbow_flexion_deg() == pytest.approx(49.0)

    # Left-handed golfer: trail side is L (LEInput, LWInputX, LWInputY), not R.
    left_events = _passing_events(handedness="left")
    left_events["impact"]["joint_limit_margin_deg"]["RWInputX"] = 0.0  # lead wrist!
    left_frames = {
        phase: _FakeSwingFrame(
            elbow_flexion_deg=ev["elbow_flexion_deg"],
            joint_limit_margin_deg=ev["joint_limit_margin_deg"],
        )
        for phase, ev in left_events.items()
    }
    audit_l = audit_swing_refit_margins(left_frames, _GATE, handedness="left")
    assert audit_l.passed is True
    assert audit_l.handedness == "left"
    assert audit_l.sample_for("impact").trail_wrist_margin_deg == pytest.approx(9.5)


def test_audits_committed_swing_refit_report_against_declared_gate() -> None:
    report = load_swing_refit_report(_SWING_REFIT_REPORT)
    audit = audit_swing_refit_margins(report, _GATE, handedness="right")

    assert audit.bundle_sha256 == report["bundle_sha256"]
    assert [s.phase for s in audit.samples] == list(_GATE.swing_phases)

    expected_pass = True
    for phase in _GATE.swing_phases:
        ev = report["events"][phase]
        margins = ev["joint_limit_margin_deg"]
        expected_wrist = min(
            float(v) for k, v in margins.items() if k.startswith("RWInput")
        )
        expected_elbow = float(margins["REInput"])
        expected_flex = float(ev["elbow_flexion_deg"]["trail"])
        sample = audit.sample_for(phase)
        assert sample.trail_wrist_margin_deg == pytest.approx(expected_wrist)
        assert sample.trail_elbow_margin_deg == pytest.approx(expected_elbow)
        assert sample.trail_elbow_flexion_deg == pytest.approx(expected_flex)
        if (
            expected_wrist < _GATE.min_trail_wrist_margin_deg
            or expected_elbow < _GATE.min_trail_elbow_margin_deg
            or expected_flex < _GATE.min_trail_elbow_flexion_deg
        ):
            expected_pass = False

    assert audit.passed is expected_pass
    if expected_pass:
        assert audit.report is not None
        assert audit.failure_reason is None
    else:
        assert audit.report is None
        assert audit.failure_reason is not None


@pytest.mark.parametrize(
    ("phase", "mutate_key", "sub_key", "bad_value", "expected_fragment"),
    [
        ("impact", "joint_limit_margin_deg", "RWInputX", 0.0, "impact"),
        ("impact", "joint_limit_margin_deg", "RWInputY", -2.5, "impact"),
        ("top", "joint_limit_margin_deg", "REInput", 2.9, "top"),
        ("finish", "elbow_flexion_deg", "trail", 7.5, "finish"),
    ],
)
def test_audit_reports_failure_for_each_threshold_violation(
    phase: str,
    mutate_key: str,
    sub_key: str,
    bad_value: float,
    expected_fragment: str,
) -> None:
    events = _passing_events()
    events[phase][mutate_key][sub_key] = bad_value
    audit = audit_swing_refit_margins({"events": events}, _GATE)

    assert audit.passed is False
    assert audit.report is None
    assert audit.failure_reason is not None
    assert expected_fragment in audit.failure_reason
    # Signed out-of-band margins are never clamped to zero.
    if bad_value < 0.0:
        assert audit.sample_for(phase).trail_wrist_margin_deg == pytest.approx(
            bad_value
        )


def test_bad_inputs_are_refused_fail_closed(tmp_path: Path) -> None:
    events = _passing_events()

    # Invalid handedness
    with pytest.raises(ValueError, match="handedness"):
        extract_swing_margin_samples(events, _GATE, handedness="both")  # type: ignore[arg-type]

    # Invalid gate config type
    with pytest.raises(TypeError, match="WristBlendGateConfig"):
        extract_swing_margin_samples(events, {})  # type: ignore[arg-type]

    # Missing required phase
    missing = {k: v for k, v in events.items() if k != "impact"}
    with pytest.raises(ValueError, match="impact"):
        extract_swing_margin_samples(missing, _GATE)

    # Extra unknown phase
    extra = {**events, "transition": events["top"]}
    with pytest.raises(ValueError, match="transition"):
        extract_swing_margin_samples(extra, _GATE)

    # Missing trail wrist coordinates
    no_wrist = _passing_events()["address"]
    no_wrist["joint_limit_margin_deg"].pop("RWInputX")
    no_wrist["joint_limit_margin_deg"].pop("RWInputY")
    with pytest.raises(ValueError, match="RWInput"):
        extract_phase_margin_sample("address", no_wrist)

    # Missing trail elbow margin
    no_elbow = _passing_events()["address"]
    no_elbow["joint_limit_margin_deg"].pop("REInput")
    with pytest.raises(ValueError, match="REInput"):
        extract_phase_margin_sample("address", no_elbow)

    # Boolean disguised as numeric margin
    bool_ev = _passing_events()["address"]
    bool_ev["joint_limit_margin_deg"]["RWInputX"] = True
    with pytest.raises(TypeError, match="RWInputX"):
        extract_phase_margin_sample("address", bool_ev)

    # Non-finite float
    nan_ev = _passing_events()["address"]
    nan_ev["elbow_flexion_deg"]["trail"] = math.nan
    with pytest.raises(ValueError, match="finite"):
        extract_phase_margin_sample("address", nan_ev)

    # Non-object or NaN JSON file rejected on load
    bad_json = tmp_path / "nan.json"
    bad_json.write_text('{"events": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        load_swing_refit_report(bad_json)

    list_json = tmp_path / "list.json"
    list_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(TypeError, match="mapping"):
        load_swing_refit_report(list_json)
