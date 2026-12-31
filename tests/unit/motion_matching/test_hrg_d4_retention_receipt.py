"""HRG-D4 (#13177) retention-receipt comparator, against synthetic receipts only.

The receipts built here are synthetic: no capture, bundle or refit stands
behind them. They exercise the comparator's contract, never the physics, and
the comparator must refuse to call a synthetic pass qualifying evidence.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from src.shared.python.motion_matching.hrg_d4_retention_receipt import (
    MAX_PINNED_FRACTION,
    PIN_TOLERANCE_DEG,
    RECEIPT_SCHEMA,
    RMS_RETENTION_MARGIN_MM,
    compare_retention_receipts,
)
from src.shared.python.motion_matching.range_of_motion import HUMAN_RANGES_DEG

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[3]

_CAPTURE = "c" * 64
_MASK = "a" * 64


def _receipt(bundle: str, rms_mm: float, *, kind: str = "synthetic") -> dict[str, Any]:
    return {
        "schema": RECEIPT_SCHEMA,
        "evidence_kind": kind,
        "provenance": {
            "spec_sha256": "5" * 64,
            "bundle_sha256": bundle * 64,
            "capture_sha256": _CAPTURE,
            "command": "python3 -m synthetic.refit --capture capture-A",
            "main_sha": "f" * 40,
        },
        "held_out": {"mask_sha256": _MASK, "marker_rms_mm": rms_mm},
        "pinning": {"tolerance_deg": PIN_TOLERANCE_DEG, "frames": 400, "pinned": 4},
        "trunk_angle_range_deg": {
            "SpineInputX": [-20.0, 25.0],
            "SpineInputY": [-30.0, 30.0],
            "TorsoInput": [-80.0, 60.0],
        },
    }


@pytest.fixture
def baseline() -> dict[str, Any]:
    return _receipt("b", 50.9)


@pytest.fixture
def candidate() -> dict[str, Any]:
    return _receipt("d", 51.5)


def _gate(verdict: Any, name: str) -> Any:
    return {g.name: g for g in verdict.gates}[name]


def test_contract_constants_match_issue_numbers() -> None:
    assert RMS_RETENTION_MARGIN_MM == 1.0
    assert PIN_TOLERANCE_DEG == 0.5
    assert MAX_PINNED_FRACTION == 0.02


def test_synthetic_pair_meeting_every_gate_passes_but_never_qualifies(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> None:
    verdict = compare_retention_receipts(baseline, candidate)
    assert verdict.status == "PASSED"
    assert verdict.evidence_defects == ()
    assert verdict.synthetic is True
    assert verdict.qualifies is False
    assert {g.name for g in verdict.gates} == {
        "held_out_marker_rms_retention",
        "pinned_frame_fraction",
        "trunk_angle:SpineInputX",
        "trunk_angle:SpineInputY",
        "trunk_angle:TorsoInput",
    }


def test_measured_pair_meeting_every_gate_qualifies() -> None:
    verdict = compare_retention_receipts(
        _receipt("b", 50.9, kind="measured"), _receipt("d", 51.9, kind="measured")
    )
    assert verdict.status == "PASSED"
    assert verdict.qualifies is True


def test_rms_above_baseline_plus_one_mm_is_rejected(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> None:
    candidate["held_out"]["marker_rms_mm"] = 55.3  # SHOW-A9 measured +4.4 mm
    verdict = compare_retention_receipts(baseline, candidate)
    gate = _gate(verdict, "held_out_marker_rms_retention")
    assert verdict.status == "REJECTED"
    assert gate.passed is False
    assert gate.threshold == pytest.approx(51.9)
    assert gate.measured == pytest.approx(55.3)


def test_pinned_fraction_above_two_percent_is_rejected(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> None:
    candidate["pinning"]["pinned"] = 9  # 9 / 400 = 2.25 %
    verdict = compare_retention_receipts(baseline, candidate)
    gate = _gate(verdict, "pinned_frame_fraction")
    assert verdict.status == "REJECTED"
    assert gate.measured == pytest.approx(0.0225)


def test_trunk_angle_outside_human_range_is_rejected(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> None:
    hi = HUMAN_RANGES_DEG["SpineInputX"][1]
    candidate["trunk_angle_range_deg"]["SpineInputX"] = [-20.0, hi + 0.1]
    verdict = compare_retention_receipts(baseline, candidate)
    assert verdict.status == "REJECTED"
    assert _gate(verdict, "trunk_angle:SpineInputX").passed is False
    assert _gate(verdict, "trunk_angle:TorsoInput").passed is True


_SECTIONS = {
    "provenance": ("spec_sha256", "bundle_sha256", "command", "capture_sha256"),
    "held_out": ("mask_sha256", "marker_rms_mm"),
    "pinning": ("frames", "pinned", "tolerance_deg"),
    "trunk_angle_range_deg": (),
}
_FIELDS = [*_SECTIONS, "provenance.main_sha"] + [
    f"{section}.{key}" for section, keys in _SECTIONS.items() for key in keys
]


@pytest.mark.parametrize("field", _FIELDS)
def test_missing_candidate_evidence_fails_closed(
    baseline: dict[str, Any], candidate: dict[str, Any], field: str
) -> None:
    *parents, leaf = field.split(".")
    del (candidate[parents[0]] if parents else candidate)[leaf]
    verdict = compare_retention_receipts(baseline, candidate)
    assert verdict.status == "INCOMPLETE"
    assert verdict.gates == ()
    assert verdict.qualifies is False
    assert any(f"candidate.{field}" in d for d in verdict.evidence_defects)


def test_baseline_needs_only_provenance_and_held_out(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> None:
    del baseline["pinning"], baseline["trunk_angle_range_deg"]
    assert compare_retention_receipts(baseline, candidate).status == "PASSED"
    del baseline["held_out"]["marker_rms_mm"]
    verdict = compare_retention_receipts(baseline, candidate)
    assert verdict.status == "INCOMPLETE"
    assert any("baseline.held_out.marker_rms_mm" in d for d in verdict.evidence_defects)


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda b, c: c["held_out"].update(mask_sha256="e" * 64), "mask"),
        (lambda b, c: c["provenance"].update(capture_sha256="e" * 64), "capture"),
        (lambda b, c: c["provenance"].update(bundle_sha256="b" * 64), "bundle"),
        (lambda b, c: c.update(schema="hrg-d4-retention-receipt/v0"), "schema"),
        (lambda b, c: c.update(evidence_kind="guessed"), "evidence_kind"),
        (lambda b, c: c["pinning"].update(tolerance_deg=1.0), "tolerance_deg"),
        (lambda b, c: c["pinning"].update(pinned=401), "pinned"),
        (lambda b, c: c["pinning"].update(frames=0), "frames"),
        (lambda b, c: c["pinning"].update(frames=True), "frames"),
        (lambda b, c: c["pinning"].update(pinned=4.0), "pinned"),
        (lambda b, c: c["pinning"].update(pinned=-1), "pinned"),
        (lambda b, c: c["held_out"].update(marker_rms_mm=float("nan")), "rms"),
        (lambda b, c: c["held_out"].update(marker_rms_mm=10**400), "rms"),
        (lambda b, c: b["held_out"].update(marker_rms_mm=10**400), "rms"),
        (lambda b, c: c["pinning"].update(tolerance_deg=10**400), "tolerance_deg"),
        (
            lambda b, c: c["trunk_angle_range_deg"].update(SpineInputX=[0.0, 10**400]),
            "SpineInputX",
        ),
        (lambda b, c: b["held_out"].update(marker_rms_mm=-1.0), "rms"),
        (lambda b, c: c["provenance"].update(spec_sha256="xyz"), "spec_sha256"),
        (lambda b, c: c["provenance"].update(main_sha="f" * 64), "main_sha"),
        (lambda b, c: c["provenance"].update(command="  "), "command"),
        (lambda b, c: c.update(trunk_angle_range_deg={}), "trunk"),
        (
            lambda b, c: c["trunk_angle_range_deg"].update(SpineInputX=[10.0, -10.0]),
            "SpineInputX",
        ),
        (
            lambda b, c: c["trunk_angle_range_deg"].update(lumbar_flexion=[0.0, 1.0]),
            "lumbar_flexion",
        ),
    ],
)
def test_inconsistent_evidence_fails_closed(
    baseline: dict[str, Any], candidate: dict[str, Any], mutate: Any, fragment: str
) -> None:
    mutate(baseline, candidate)
    verdict = compare_retention_receipts(baseline, candidate)
    assert verdict.status == "INCOMPLETE"
    assert verdict.gates == ()
    assert any(fragment in d for d in verdict.evidence_defects)


def test_mixed_evidence_kinds_count_as_synthetic(baseline: dict[str, Any]) -> None:
    verdict = compare_retention_receipts(baseline, _receipt("d", 51.0, kind="measured"))
    assert verdict.status == "PASSED"
    assert verdict.synthetic is True
    assert verdict.qualifies is False


def test_non_mapping_receipt_raises_type_error(baseline: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match="candidate"):
        compare_retention_receipts(baseline, ["not", "a", "receipt"])  # type: ignore[arg-type]


def test_comparator_does_not_mutate_inputs(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> None:
    before = copy.deepcopy((baseline, candidate))
    compare_retention_receipts(baseline, candidate)
    assert (baseline, candidate) == before


def test_fails_closed_under_python_dash_o(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> None:
    del candidate["provenance"]["bundle_sha256"]
    script = (
        "import json, sys\n"
        "from src.shared.python.motion_matching.hrg_d4_retention_receipt import "
        "compare_retention_receipts\n"
        "b, c = json.loads(sys.stdin.read())\n"
        "print(compare_retention_receipts(b, c).status)\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", script],
        input=json.dumps([baseline, candidate]),
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=50,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "INCOMPLETE"
