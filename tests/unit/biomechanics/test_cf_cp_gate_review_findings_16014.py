"""Exact-head review findings on the WP-4 qualification gate (#16014, PR #16031).

Finding 1: a ``kappa_cv`` attributed to a producer the import system cannot
find was still credited, so on a branch without ``cf_cp_uncertainty_ledger``
any typed ratio qualified the sweep. Finding 2: ``QualificationGateResult`` is
frozen but its mappings were plain dicts, so a verdict validated once in
``__post_init__`` could be rewritten afterwards and exported as ``qualified``
beside a 9999 J residual and a 1e18 ceiling.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict

import pytest

from src.shared.python.biomechanics.cf_cp_perturbation import (
    KAPPA_CV_PRODUCERS,
    QualificationBounds,
    QualificationGateResult,
    QualificationInput,
    evaluate_wp2_qualification_gate,
    export_model_scenario_dict,
    run_gated_h2_radius_lock_sweep,
)

pytestmark = pytest.mark.unit

_PRODUCER = KAPPA_CV_PRODUCERS[0]
_INPUT = QualificationInput(2.0, 0.05, 0.10, 120.0, "resolved", _PRODUCER)


@pytest.fixture
def producer_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the registered producer unresolvable whatever this branch holds."""
    real_find_spec = importlib.util.find_spec

    def find_spec(name: str, package: str | None = None) -> object:
        if name.endswith(f".{_PRODUCER}"):
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


@pytest.mark.usefixtures("producer_absent")
def test_a_named_but_absent_producer_blocks_the_gate() -> None:
    """Naming a module that does not resolve is not WP-2 evidence."""
    gate = evaluate_wp2_qualification_gate(_INPUT, QualificationBounds())
    assert gate.passed is False
    assert gate.evaluated_inputs["kappa_cv_producer_importable"] is False
    assert any("does not resolve" in item for item in gate.violations)


@pytest.mark.usefixtures("producer_absent")
def test_the_sweep_does_not_run_without_its_kappa_producer() -> None:
    """The review's probe: no producer, so no qualified rows are emitted."""
    report = run_gated_h2_radius_lock_sweep(_INPUT)
    assert report.gate.passed is False
    assert report.samples == ()


@pytest.mark.usefixtures("producer_absent")
def test_a_hand_built_pass_cannot_credit_an_absent_producer() -> None:
    """The verdict re-derives the rule, so a direct construction is refused."""
    blocked = evaluate_wp2_qualification_gate(_INPUT, QualificationBounds())
    with pytest.raises(ValueError, match="does not resolve"):
        QualificationGateResult(
            passed=True,
            gate_status="qualified",
            violations=(),
            applied_bounds=dict(blocked.applied_bounds),
            evaluated_inputs=dict(blocked.evaluated_inputs),
            bounds_source=dict(blocked.bounds_source),
        )


@pytest.mark.usefixtures("kappa_producer_on_branch")
@pytest.mark.parametrize(
    ("mapping", "key", "value"),
    [
        ("evaluated_inputs", "power_balance_residual_j", 9999.0),
        ("applied_bounds", "max_power_residual_j", 1e18),
        ("bounds_source", "record", "anything.yaml"),
    ],
)
def test_a_validated_verdict_cannot_be_rewritten_in_place(
    mapping: str, key: str, value: object
) -> None:
    """Every published mapping is read-only once the verdict is validated."""
    report = run_gated_h2_radius_lock_sweep(_INPUT)
    published = getattr(report.gate, mapping)
    with pytest.raises(TypeError):
        published[key] = value
    with pytest.raises(TypeError):
        published.update({key: value})
    with pytest.raises(TypeError):
        del published[key]
    with pytest.raises(TypeError):
        published |= {key: value}
    assert export_model_scenario_dict(report)["gate"][mapping][key] != value


@pytest.mark.usefixtures("kappa_producer_on_branch")
def test_a_frozen_verdict_still_round_trips_through_asdict() -> None:
    """Freezing must not break the dataclass round trip callers rely on."""
    gate = evaluate_wp2_qualification_gate(_INPUT, QualificationBounds())
    rebuilt = QualificationGateResult(**asdict(gate))
    assert rebuilt == gate
    assert rebuilt.to_dict() == gate.to_dict()
