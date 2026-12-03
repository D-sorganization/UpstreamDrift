"""TDD tests for five-engine adapter conformance against the A1 fixture (#15794 B3)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.config import parity_adapter_conformance as pac
from src.config.parity_tolerances_loader import registered_maximum
from src.motion_capture.a1_reference_fixture import load_fixture

pytestmark = [pytest.mark.unit]

_SHA = "ab" * 32
_GOLDEN = "cd" * 32


def _within(capability: str) -> dict[str, float]:
    """Every registered bound of ``capability`` at exactly half its maximum."""
    tol = pac.tolerance_id_for(capability)
    return {b: 0.5 * registered_maximum(tol, b) for b in pac.registered_bounds(tol)}


def _evidence(engine: str = "drake", capability: str = "prescribed_kinematics"):
    prov = {"engine_version": "1.0"}
    if engine == "pinocchio":
        prov |= {"external_solver": "proxsuite", "external_solver_version": "0.6"}
    if engine == "simscape":
        prov |= {
            "offline_golden_sha256": _GOLDEN,
            "golden_fixture_id": pac.a1_fixture_id(),
            "golden_model_sha256": _SHA,
            "beam_discretization_elements": "12",
        }
    return pac.ConformanceEvidence(
        engine, capability, pac.a1_fixture_id(), _SHA, _within(capability), prov
    )


def test_comparators_are_the_matrix_engines_without_the_reference() -> None:
    """B3 covers exactly the five comparators of the v2 matrix, never MuJoCo."""
    assert pac.COMPARATOR_ENGINES == (
        "drake",
        "myosuite",
        "opensim",
        "pinocchio",
        "simscape",
    )
    assert pac.REFERENCE_ENGINE == "mujoco"


def test_a1_fixture_id_binds_schema_capture_and_digest() -> None:
    """The fixture id is derived from the committed A1 pin, not typed by hand."""
    fx = load_fixture()
    fid = pac.a1_fixture_id()
    assert (
        fid == f"{fx['schema']}#{fx['capture']['id']}@sha256:{fx['capture']['sha256']}"
    )


@pytest.mark.parametrize(
    "engine", ["drake", "myosuite", "opensim", "pinocchio", "simscape"]
)
@pytest.mark.parametrize(
    "capability",
    [
        "prescribed_kinematics",
        "instantaneous_dynamics",
        "grip_flexible_shaft",
        "ground_contact",
    ],
)
def test_in_budget_evidence_conforms_for_every_engine_and_capability(
    engine: str, capability: str
) -> None:
    """Complete in-budget evidence conforms and yields a B1-valid verified cell."""
    verdict = pac.evaluate_adapter_conformance(_evidence(engine, capability))
    assert verdict.conforming, verdict.violations
    cell = pac.verified_cell(verdict)
    assert cell == {
        "status": "verified",
        "fixture_id": pac.a1_fixture_id(),
        "tolerance_id": pac.tolerance_id_for(capability),
    }


def test_exceeding_or_missing_bounds_fail_closed() -> None:
    """A bound over budget, absent, extra, or non-finite never conforms."""
    ev = _evidence()
    over = dict(ev.measurements, landmark_error_mm=0.1000001)
    v = pac.evaluate_adapter_conformance(replace(ev, measurements=over))
    assert "bound_exceeded:landmark_error_mm" in v.violations and not v.conforming
    missing = {k: x for k, x in ev.measurements.items() if k != "angular_error_mrad"}
    v = pac.evaluate_adapter_conformance(replace(ev, measurements=missing))
    assert "bound_missing:angular_error_mrad" in v.violations
    extra = dict(ev.measurements, made_up_mm=0.0)
    v = pac.evaluate_adapter_conformance(replace(ev, measurements=extra))
    assert "bound_unregistered:made_up_mm" in v.violations
    nan = dict(ev.measurements, landmark_error_mm=float("nan"))
    v = pac.evaluate_adapter_conformance(replace(ev, measurements=nan))
    assert "bound_non_finite:landmark_error_mm" in v.violations
    neg = dict(ev.measurements, landmark_error_mm=-1.0)
    v = pac.evaluate_adapter_conformance(replace(ev, measurements=neg))
    assert "bound_negative:landmark_error_mm" in v.violations
    with pytest.raises(ValueError):
        pac.verified_cell(v)


def test_boundary_value_equal_to_registered_max_conforms() -> None:
    """The registered maximum itself is inside the budget (``<=``)."""
    ev = _evidence()
    at = dict(
        ev.measurements,
        landmark_error_mm=registered_maximum(
            "prescribed_kinematics", "landmark_error_mm"
        ),
    )
    assert pac.evaluate_adapter_conformance(replace(ev, measurements=at)).conforming


def test_identity_mismatches_fail_closed() -> None:
    """Wrong fixture, bad model hash, reference engine, or unknown capability fail."""
    ev = _evidence()
    v = pac.evaluate_adapter_conformance(replace(ev, fixture_id="capture-B"))
    assert "fixture_id_mismatch" in v.violations
    v = pac.evaluate_adapter_conformance(replace(ev, model_sha256="xyz"))
    assert "model_sha256_invalid" in v.violations
    v = pac.evaluate_adapter_conformance(replace(ev, engine="mujoco"))
    assert "engine_not_comparator:mujoco" in v.violations
    v = pac.evaluate_adapter_conformance(replace(ev, capability="teleportation"))
    assert "capability_unknown:teleportation" in v.violations
    v = pac.evaluate_adapter_conformance(replace(ev, provenance={}))
    assert "provenance_missing:engine_version" in v.violations


def test_pinocchio_constrained_contact_requires_external_solver() -> None:
    """Pinocchio grip/contact evidence must name its pinned external solver."""
    ev = _evidence("pinocchio", "ground_contact")
    v = pac.evaluate_adapter_conformance(
        replace(ev, provenance={"engine_version": "3"})
    )
    assert "provenance_missing:external_solver" in v.violations
    assert "provenance_missing:external_solver_version" in v.violations
    free = replace(_evidence("pinocchio", "instantaneous_dynamics"))
    free = replace(free, provenance={"engine_version": "3"})
    assert pac.evaluate_adapter_conformance(free).conforming


def test_simscape_offline_golden_must_match_fixture_and_model() -> None:
    """Simscape golden evidence is bound to the same fixture id and model hash."""
    ev = _evidence("simscape", "grip_flexible_shaft")
    for key, bad, code in (
        ("golden_fixture_id", "capture-B", "golden_fixture_id_mismatch"),
        ("golden_model_sha256", "ef" * 32, "golden_model_sha256_mismatch"),
        ("offline_golden_sha256", "nothex", "offline_golden_sha256_invalid"),
        ("beam_discretization_elements", "0", "beam_discretization_invalid"),
    ):
        prov = dict(ev.provenance, **{key: bad})
        v = pac.evaluate_adapter_conformance(replace(ev, provenance=prov))
        assert code in v.violations and not v.conforming
    prov = {
        k: x for k, x in ev.provenance.items() if k != "beam_discretization_elements"
    }
    v = pac.evaluate_adapter_conformance(replace(ev, provenance=prov))
    assert "provenance_missing:beam_discretization_elements" in v.violations


def test_unavailable_engine_is_recorded_never_verified() -> None:
    """A missing engine yields a failing verdict, not a skip or a pass."""
    v = pac.unavailable_verdict("drake", "ground_contact", "pydrake not installed")
    assert not v.conforming
    assert v.violations == ("engine_unavailable:pydrake not installed",)
    with pytest.raises(ValueError):
        pac.verified_cell(v)
    with pytest.raises(ValueError):
        pac.unavailable_verdict("drake", "ground_contact", " ")


def test_evidence_round_trips_through_json() -> None:
    """Evidence serializes to JSON and back without loss."""
    ev = _evidence("simscape", "ground_contact")
    back = pac.ConformanceEvidence.from_dict(json.loads(json.dumps(ev.to_dict())))
    assert back == ev
    assert pac.evaluate_adapter_conformance(back).conforming
    with pytest.raises(ValueError):
        pac.ConformanceEvidence.from_dict({"engine": "drake"})
