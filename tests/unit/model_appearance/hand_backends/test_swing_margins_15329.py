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
    / "docs/development/full_body_models/evidence/hands_on_club/swing_refit_report.json"
)
_Q = cast(dict[str, Any], load_hand_visual_quality())
_GATE = WristBlendGateConfig.from_mapping(_Q["blended_wrist_gate_15329"])


@dataclasses.dataclass(frozen=True)
class _FakeSwingFrame:
    """Minimal structural twin of ``skinned_swing_refit.SwingFrame``."""

    elbow_flexion_deg: dict[str, float]
    joint_limit_margin_deg: dict[str, float]


def _phase_event(
    prefix: str, other: str, flex: float, e_m: float, wx: float, wy: float
) -> dict[str, Any]:
    return {
        "elbow_flexion_deg": {"lead": 35.0, "trail": flex},
        "joint_limit_margin_deg": {
            f"{other}EInput": 36.0,
            f"{other}WInputX": 18.0,
            f"{other}WInputY": 12.0,
            f"{prefix}EInput": e_m,
            f"{prefix}WInputX": wx,
            f"{prefix}WInputY": wy,
        },
    }


def _passing_events(*, handedness: str = "right") -> dict[str, dict[str, Any]]:
    p, o = ("R", "L") if handedness == "right" else ("L", "R")
    return {
        "address": _phase_event(p, o, 55.0, 60.0, 12.0, 34.0),
        "top": _phase_event(p, o, 113.0, 36.0, 26.0, 42.0),
        "impact": _phase_event(p, o, 60.0, 65.0, 9.5, 61.0),
        "finish": _phase_event(p, o, 49.0, 54.0, 17.5, 35.0),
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
    assert audit_r.report is not None and audit_r.failure_reason is None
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

    # Left-handed golfer: trail side is L (LEInput, LWInput*), lead R=0 does not fail.
    left_events = _passing_events(handedness="left")
    left_events["impact"]["joint_limit_margin_deg"]["RWInputX"] = 0.0
    left_frames = {
        phase: _FakeSwingFrame(ev["elbow_flexion_deg"], ev["joint_limit_margin_deg"])
        for phase, ev in left_events.items()
    }
    audit_l = audit_swing_refit_margins(left_frames, _GATE, handedness="left")
    assert audit_l.passed is True and audit_l.handedness == "left"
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
        exp_w = min(float(v) for k, v in margins.items() if k.startswith("RWInput"))
        exp_e = float(margins["REInput"])
        exp_f = float(ev["elbow_flexion_deg"]["trail"])
        sample = audit.sample_for(phase)
        assert sample.trail_wrist_margin_deg == pytest.approx(exp_w)
        assert sample.trail_elbow_margin_deg == pytest.approx(exp_e)
        assert sample.trail_elbow_flexion_deg == pytest.approx(exp_f)
        if (
            exp_w < _GATE.min_trail_wrist_margin_deg
            or exp_e < _GATE.min_trail_elbow_margin_deg
            or exp_f < _GATE.min_trail_elbow_flexion_deg
        ):
            expected_pass = False

    assert audit.passed is expected_pass
    assert (audit.report is not None) is expected_pass
    assert (audit.failure_reason is None) is expected_pass


@pytest.mark.parametrize(
    ("phase", "mutate_key", "sub_key", "bad_value"),
    [
        ("impact", "joint_limit_margin_deg", "RWInputX", 0.0),
        ("impact", "joint_limit_margin_deg", "RWInputY", -2.5),
        ("top", "joint_limit_margin_deg", "REInput", 2.9),
        ("finish", "elbow_flexion_deg", "trail", 7.5),
    ],
)
def test_audit_reports_failure_for_each_threshold_violation(
    phase: str, mutate_key: str, sub_key: str, bad_value: float
) -> None:
    events = _passing_events()
    events[phase][mutate_key][sub_key] = bad_value
    audit = audit_swing_refit_margins({"events": events}, _GATE)
    assert audit.passed is False and audit.report is None
    assert audit.failure_reason is not None and phase in audit.failure_reason
    if bad_value < 0.0:
        assert audit.sample_for(phase).trail_wrist_margin_deg == pytest.approx(
            bad_value
        )


def test_bad_inputs_are_refused_fail_closed(tmp_path: Path) -> None:
    events = _passing_events()
    with pytest.raises(ValueError, match="handedness"):
        extract_swing_margin_samples(events, _GATE, handedness="both")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="WristBlendGateConfig"):
        extract_swing_margin_samples(events, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="impact"):
        extract_swing_margin_samples(
            {k: v for k, v in events.items() if k != "impact"}, _GATE
        )
    with pytest.raises(ValueError, match="transition"):
        extract_swing_margin_samples({**events, "transition": events["top"]}, _GATE)

    no_wrist = _passing_events()["address"]
    no_wrist["joint_limit_margin_deg"].pop("RWInputX")
    no_wrist["joint_limit_margin_deg"].pop("RWInputY")
    with pytest.raises(ValueError, match="RWInput"):
        extract_phase_margin_sample("address", no_wrist)

    for missing_axis in ("RWInputX", "RWInputY"):
        one_axis = _passing_events()["address"]
        one_axis["joint_limit_margin_deg"].pop(missing_axis)
        with pytest.raises(ValueError, match=missing_axis):
            extract_phase_margin_sample("address", one_axis)

    no_elbow = _passing_events()["address"]
    no_elbow["joint_limit_margin_deg"].pop("REInput")
    with pytest.raises(ValueError, match="REInput"):
        extract_phase_margin_sample("address", no_elbow)

    bool_ev = _passing_events()["address"]
    bool_ev["joint_limit_margin_deg"]["RWInputX"] = True
    with pytest.raises(TypeError, match="RWInputX"):
        extract_phase_margin_sample("address", bool_ev)

    nan_ev = _passing_events()["address"]
    nan_ev["elbow_flexion_deg"]["trail"] = math.nan
    with pytest.raises(ValueError, match="finite"):
        extract_phase_margin_sample("address", nan_ev)

    bad_json = tmp_path / "nan.json"
    bad_json.write_text('{"events": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        load_swing_refit_report(bad_json)

    list_json = tmp_path / "list.json"
    list_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(TypeError, match="mapping"):
        load_swing_refit_report(list_json)


def test_report_selects_the_trail_side_and_refuses_a_conflicting_override() -> None:
    events = _passing_events(handedness="left")
    events["impact"]["joint_limit_margin_deg"]["LWInputY"] = 1.25
    report = {"events": events, "handedness": "left"}
    audit = audit_swing_refit_margins(report, _GATE)
    assert audit.handedness == "left" and not audit.passed
    assert audit.samples == extract_swing_margin_samples(report, _GATE)
    with pytest.raises(ValueError, match="handedness"):
        audit_swing_refit_margins(report, _GATE, handedness="right")
    with pytest.raises(ValueError, match="handedness"):
        audit_swing_refit_margins({**report, "handedness": None}, _GATE)


def test_a_sub_degree_breach_is_not_reported_as_equality() -> None:
    events = _passing_events()
    events["impact"]["joint_limit_margin_deg"]["RWInputX"] = 2.99999
    audit = audit_swing_refit_margins(events, _GATE)
    assert not audit.passed and audit.failure_reason
    assert "2.99999" in audit.failure_reason


def test_overflow_in_a_report_raises_a_margin_error() -> None:
    events = _passing_events()
    events["impact"]["joint_limit_margin_deg"]["RWInputX"] = 10**400
    with pytest.raises(ValueError, match="RWInputX"):
        audit_swing_refit_margins(events, _GATE)


@pytest.fixture
def exporter(monkeypatch, tmp_path):
    """Real report and image writers, synthetic refits and offscreen pixels."""
    pytest.importorskip("mujoco")
    pytest.importorskip("PIL")
    import numpy as np
    from docs.development.full_body_models.evidence.hands_on_club import (
        render_swing_refit as script,
    )
    from src.engines.physics_engines.mujoco.python.skinned_arm_refit import ArmRefit

    class SyntheticGolfer:
        def __init__(self, spec):
            pass

        def draw(self, q, views):
            return np.full((4, 4, 3), int(q[0]), dtype=np.uint8)

    bundle = tmp_path / "synthetic.npz"
    spec = {"subject": {"handedness": "left"}, "coordinate_order": ["LEInput"]}
    qs = np.arange(4.0).reshape(-1, 1)
    np.savez(bundle, spec=json.dumps(spec).encode(), reference_q=qs)
    receipt = tmp_path / "events.json"
    receipt.write_text(
        json.dumps({"event_frames": {"impact": 2, "top": 1, "address": 0}})
    )
    frames = {}
    for i, event in enumerate(_passing_events(handedness="left").values()):
        refit = ArmRefit(qs[i], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {"trail": 10.0})
        frames[i] = script.SwingFrame(refit, **event)
    monkeypatch.setattr(script, "HERE", tmp_path)
    monkeypatch.setattr(script, "BUNDLE", bundle)
    monkeypatch.setattr(script, "EVENT_RECEIPT", receipt)
    monkeypatch.setattr(script, "STRIDE", 1)
    monkeypatch.setattr(script, "skinned_golfer", lambda spec: spec)
    monkeypatch.setattr(script, "_Golfer", SyntheticGolfer)
    monkeypatch.setattr(script, "_solve_all", lambda *args: frames)
    return script, frames


@pytest.mark.parametrize("margin,passed", [(3.0, True), (2.99999, False)])
def test_export_checks_unrounded_margins_at_every_event(exporter, margin, passed):
    script, frames = exporter
    frames[2].joint_limit_margin_deg["LWInputX"] = margin
    frames[2].joint_limit_margin_deg["RWInputY"] = 0.0  # lead in a left-handed swing
    script.main()
    report = load_swing_refit_report(script.HERE / "swing_refit_report.json")
    assert report["handedness"] == "left"
    assert list(report["events"]) == list(_GATE.swing_phases)
    assert report["events"]["impact"]["joint_limit_margin_deg"]["LWInputX"] == margin
    audit = audit_swing_refit_margins(report, _GATE)
    assert audit.passed is passed
    saved = report["trail_margin_audit"]
    assert saved == json.loads(json.dumps(dataclasses.asdict(audit)))
    assert saved["bundle_sha256"] == script.sha256(script.BUNDLE)
    if not passed:
        assert "impact" in saved["failure_reason"]


@pytest.mark.parametrize("invalid", [True, 1.5, -1, 0, 2, 4, 10**100])
def test_bad_event_indices_do_not_generate_evidence(exporter, invalid) -> None:
    script, _ = exporter
    bad = {"address": 0, "top": invalid, "impact": 2}
    script.EVENT_RECEIPT.write_text(json.dumps({"event_frames": bad}))
    with pytest.raises(ValueError, match="frame"):
        script.main()
    assert not list(script.HERE.glob("swing_refit.*"))
    assert not (script.HERE / "swing_refit_report.json").exists()


def test_unmeasured_lead_angle_does_not_publish_nonfinite_json(exporter):
    script, frames = exporter
    frames[2].joint_limit_margin_deg["RWInputX"] = math.nan
    with pytest.raises(ValueError, match="JSON|finite"):
        script.main()
    assert not list(script.HERE.glob("swing_refit*"))


def test_an_explicit_finish_must_be_the_last_frame(exporter):
    script, _ = exporter
    receipt = json.loads(script.EVENT_RECEIPT.read_text())
    receipt["event_frames"]["finish"] = 2
    script.EVENT_RECEIPT.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="frame"):
        script.main()
    assert not list(script.HERE.glob("swing_refit*"))
