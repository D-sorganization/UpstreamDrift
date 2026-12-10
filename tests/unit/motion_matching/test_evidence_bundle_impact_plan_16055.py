"""The migrated evidence bundle must carry the source run's ball-impact plan.

``scripts.same_input_bundle export`` hands the run's impact plan and reference
split to :func:`generate_reference_bundle` (GCV-20), so a v1 bundle records the
contact it was tracked with.  The trunk-visuals evidence generator called that
same generator with neither argument, so ``driver_v2_bundle.npz`` recorded
``ball_impact: null`` and ``impact_split_time_s: null``: the best-match render
of the demo swing had no ball to strike (#16055, defect 1).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching import full_body_migration as migration
from src.shared.python.motion_matching import full_body_v2_calibration as calibration
from src.shared.python.motion_matching import full_body_v2_geometry as geometry
from src.shared.python.motion_matching.impact_force import (
    PASSAGE_ARM_LEAD_S,
    ImpactForce,
)
from src.shared.python.motion_matching.same_input import InputBundle
from src.shared.python.motion_matching.same_input import reference
from src.tools.code_quality_check import check_file

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / (
    "docs/development/full_body_models/evidence/trunk_visuals/"
    "render_trunk_visuals_evidence.py"
)
# Measured on the committed ground_support/anthro_driver_drake receipt.
IMPACT_S = 1.3252370390234545
SPLIT_S = 1.322953640157547
SPAN_S = 1.65


def _latched_record() -> dict[str, Any]:
    """The record a v1 bundle stores: a passage plan latched at its contact."""
    plan = ImpactForce(
        frame="Clubhead",
        point_in_frame=[0.0010481605, 0.0492112409, -0.0261742810],
        axis_in_frame=[-0.1510800977, -0.3703542644, -0.9165219708],
        t_start_s=IMPACT_S,
        swing_span_s=(0.0, SPAN_S),
    )
    latched = dataclasses.replace(
        plan.with_passage([0.0, 0.0, 0.0225]),
        scheduled=True,
        force_world=[120.0, -40.0, 900.0],
    )
    return latched.to_record()


def _source_bundle(provenance: dict[str, Any]) -> InputBundle:
    embedded = {"coordinate_order": ["q"], "grip_offset_m": 0.1}
    return InputBundle(
        spec_bytes=json.dumps(embedded).encode("utf-8"),
        coordinate_order=("q",),
        dt_s=0.001,
        q0=np.zeros(1),
        v0=np.zeros(1),
        efforts=np.zeros((1, 1)),
        reference_q=np.zeros((2, 1)),
        reference_v=np.zeros((2, 1)),
        reference_engine="mujoco",
        provenance=provenance,
    )


def _migrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provenance: dict[str, Any]
) -> dict[str, Any]:
    """Run the evidence generator's migration and capture its generator kwargs."""

    def generate(spec: bytes, times: np.ndarray, q: np.ndarray, **kwargs: Any):
        captured.update(kwargs)
        return dataclasses.replace(
            source, spec_bytes=spec, provenance=dict(kwargs.get("provenance") or {})
        )

    source = _source_bundle(provenance)
    v1_path = tmp_path / "v1.npz"
    source.save(v1_path)
    module_spec = importlib.util.spec_from_file_location("trunk_evidence_16055", SCRIPT)
    assert module_spec is not None and module_spec.loader is not None
    evidence = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = evidence
    module_spec.loader.exec_module(evidence)

    base_path = tmp_path / "base.json"
    base_path.write_text(
        json.dumps({"coordinate_order": ["q"], "grip_offset_m": 0.0}), encoding="utf-8"
    )
    monkeypatch.setattr(evidence, "V1_BASE_SPEC", base_path)
    monkeypatch.setattr(evidence, "V2_SPEC", tmp_path / "v2.json")
    monkeypatch.setattr(evidence, "V2_BUNDLE", tmp_path / "v2.npz")
    monkeypatch.setattr(
        geometry,
        "derive_landmark_v2_spec",
        lambda doc, **kwargs: {**doc, "topology": "synthetic-v2"},
    )
    monkeypatch.setattr(
        calibration,
        "carry_calibration",
        lambda trunk, base_v1, calibrated: {**calibrated, "topology": "synthetic-v2"},
    )
    monkeypatch.setattr(
        migration,
        "TrunkMigrator",
        lambda original, target: SimpleNamespace(
            migrate_coordinates=lambda q, order: q
        ),
    )
    captured: dict[str, Any] = {}
    monkeypatch.setattr(reference, "generate_reference_bundle", generate)
    evidence._build_v2_bundle(v1_path)
    return captured


def test_migration_wires_the_source_impact_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source bundle with a recorded contact cannot migrate it away (#16055)."""
    kwargs = _migrate(
        tmp_path,
        monkeypatch,
        {"ball_impact": _latched_record(), "impact_split_time_s": SPLIT_S},
    )
    assert kwargs.get("impact") is not None, (
        "the evidence generator dropped the ball-impact plan, so the derived "
        "bundle records no contact"
    )
    assert kwargs.get("split_time_s") == pytest.approx(SPLIT_S)


def test_wired_plan_is_rearmed_for_the_derived_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan is re-armed, not copied latched, so the v2 run finds its contact."""
    plan = _migrate(
        tmp_path,
        monkeypatch,
        {"ball_impact": _latched_record(), "impact_split_time_s": SPLIT_S},
    )["impact"]
    assert not plan.is_latched and not plan.scheduled
    assert plan.trigger == "passage"
    assert plan.t_start_s == pytest.approx(IMPACT_S - PASSAGE_ARM_LEAD_S)


def test_a_source_bundle_without_impact_still_migrates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No provenance to carry is a valid case, not an error (#16055)."""
    kwargs = _migrate(tmp_path, monkeypatch, {})
    assert kwargs.get("impact") is None
    assert kwargs.get("split_time_s") is None


def test_bundle_impact_plan_rearms_the_recorded_force() -> None:
    """The shared helper unlatches the record and keeps the split clock."""
    plan, split = reference.bundle_impact_plan(
        _source_bundle(
            {"ball_impact": _latched_record(), "impact_split_time_s": SPLIT_S}
        )
    )
    assert plan is not None and not plan.is_latched and not plan.scheduled
    assert split == pytest.approx(SPLIT_S)


def test_bundle_impact_plan_reports_no_impact_as_none() -> None:
    """A bundle that recorded no contact yields no plan and no split."""
    assert reference.bundle_impact_plan(_source_bundle({})) == (None, None)


def test_evidence_script_passes_the_repo_quality_gate() -> None:
    """`code-quality` is required and audits changed product files with
    ``check_file``; the evidence generator must clear it before CI does, so a
    public symbol without a docstring fails here first (#16365)."""
    assert check_file(SCRIPT) == []
