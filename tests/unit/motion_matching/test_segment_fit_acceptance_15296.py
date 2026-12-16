"""Acceptance gates for the tour driver (#15296)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.shared.python.motion_matching import segment_fit_acceptance as fit

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT / "docs/development/full_body_models/evidence/subject_presets"
PRESET = DIR / "tour_average_driver.json"
RECEIPT = DIR / "tour_average_driver_fit_receipt.json"


def test_real_evidence_cannot_be_promoted_to_pass() -> None:
    limits = fit.load_segment_fit_tolerances()
    receipt = fit.load_segment_fit_receipt(RECEIPT)
    assert receipt.preset_sha256 == fit.preset_digest(PRESET)
    assert not receipt.qualification_scope.forward_dynamics_qualified
    assert not receipt.qualification_scope.kinematic_fit_accepted
    assert receipt.verdict == "BLOCKED"
    assert receipt.marker_rms_residual.rms_after_m > limits.max_marker_rms_after_m
    assert {s.anatomical_group for s in receipt.segments} == set(
        limits.required_segment_groups
    )
    assert set(receipt.lead_elbow_flexion) == {"address", "impact"}
    assert {i.parameter_pair for i in receipt.identifiability_limits} == set(
        limits.required_identifiability_pairs
    )
    summary = json.loads((DIR / "tour_average_driver_fit_summary.json").read_text())
    rms = receipt.marker_rms_residual
    assert rms.n_frames == summary["frames_fitted_of_capture"][0]
    assert rms.rms_after_m == summary["ik_rms_mm"]["all"][-1] / 1000
    assert rms.rms_after_m > rms.rms_before_m
    with pytest.raises(fit.SegmentFitAcceptanceError, match="RMS"):
        fit.build_segment_fit_receipt(json.loads(RECEIPT.read_text()), PRESET)
    with pytest.raises(fit.SegmentFitAcceptanceError, match="RMS"):
        fit.validate_segment_fit_receipt(
            replace(receipt, verdict="PASSED"), limits, PRESET
        )


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -1.0])
def test_invalid_length(bad: float) -> None:
    raw = json.loads(RECEIPT.read_text())
    raw["segments"][0]["model_length_m"] = bad
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.load_segment_fit_receipt_from_mapping(raw)


@pytest.mark.parametrize(
    "value", ["private.C3D", r"C:\Users\private", "/home/private", "capture_date"]
)
def test_private_metadata(value: str) -> None:
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.check_anonymity_hygiene({"nested": [{value: "x"}]})


def test_real_default_model() -> None:
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.motion_matching.execution.spec_builder import (
        compose_anthropometric_document,
    )

    mujoco = pytest.importorskip("mujoco")
    document = compose_anthropometric_document().document
    xml, _ = export_full_body_mjcf(json.dumps(document).encode())
    model = mujoco.MjModel.from_xml_string(xml)
    scope = fit.load_segment_fit_receipt(RECEIPT).qualification_scope
    assert model.nq == model.nv == scope.baseline_nq
    assert model.nq != fit.load_segment_fit_tolerances().expected_baseline_nq

    from src.shared.python.motion_matching.club_models import DRIVER
    from src.shared.python.motion_matching.club_shaft_chain import (
        apply_shaft_chain,
        build_shaft_chain,
    )

    chain = apply_shaft_chain(document, build_shaft_chain(DRIVER))
    flex_xml, _ = export_full_body_mjcf(json.dumps(chain).encode())
    flex = mujoco.MjModel.from_xml_string(flex_xml)
    assert flex.nq == flex.nv == fit.load_segment_fit_tolerances().expected_baseline_nq
