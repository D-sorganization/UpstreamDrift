"""SHOW-C3 (#14559) acceptance line 2: one settings-sourced binding threshold.

"At the torque limit" used to be a literal 0.98 written three times (the
envelope, the matched-model solver and the reduced-plant facade). These tests
pin it to ``binding_settings.json``, make every surface read the same value,
let a spec override it, and check that bad values fail closed with
``PreconditionError`` -- also under ``python -O``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.impact_optimization import physiological_envelope as pe
from src.shared.python.impact_optimization.trajectory_optimiser import OptimiserConfig
from src.shared.python.impact_optimization.trust_region_acceptance import (
    MatchedSwingAcceptanceSpec,
    ReducedSwingModel,
    TrustRegionTargetSpec,
    optimize_impact_targets_in_trust_region,
)
from tests.unit.impact_optimization.test_matched_swing_acceptance_14559 import (
    NAMES,
    _envelope,
    _make_envelope,
    _run,
)

pytestmark = pytest.mark.unit

#: Utilisation any non-zero torque exceeds: every loaded joint reads as binding.
_EVERYTHING_BINDS = 1e-6
_BAD = (0.0, -0.1, 1.5, math.nan, math.inf, True, "0.9", None, 10**400)
_SPECS: tuple[Any, ...] = (
    OptimiserConfig,
    TrustRegionTargetSpec,
    MatchedSwingAcceptanceSpec,
)


def _reduced_envelope() -> pe.PhysiologicalEnvelope:
    """Loose envelope over the reduced plant's three joints."""
    return _make_envelope(NAMES, np.full(len(NAMES), 500.0), 2000.0)


def test_threshold_comes_from_the_settings_file_with_a_source() -> None:
    raw = json.loads(pe.BINDING_SETTINGS_PATH.read_text(encoding="utf-8"))
    assert raw["binding_utilisation_threshold"] == pe.BINDING_UTILISATION_THRESHOLD
    assert raw["sources"]["binding_utilisation_threshold"].strip()


def test_every_surface_defaults_to_the_one_setting() -> None:
    threshold = pe.BINDING_UTILISATION_THRESHOLD
    assert OptimiserConfig().binding_utilisation == threshold
    assert TrustRegionTargetSpec().binding_utilisation == threshold
    matched = MatchedSwingAcceptanceSpec(envelope=_envelope())
    assert matched.optimiser_config().binding_utilisation == threshold
    env = _envelope(first=100.0)
    at_setting = np.array([100.0 * threshold, 0.0, 0.0])
    just_below = np.array([100.0 * threshold * (1.0 - 1e-9), 0.0, 0.0])
    assert env.binding_joints(at_setting) == ("J0",)
    assert env.binding_joints(just_below) == ()


@pytest.mark.parametrize("spec", _SPECS)
@pytest.mark.parametrize("bad", _BAD)
def test_invalid_threshold_fails_closed(spec: Any, bad: object) -> None:
    kwargs: dict[str, Any] = {"binding_utilisation": bad}
    if spec is MatchedSwingAcceptanceSpec:
        kwargs["envelope"] = _envelope()
    with pytest.raises(PreconditionError):
        spec(**kwargs)


@pytest.mark.parametrize("bad", _BAD)
def test_invalid_threshold_is_refused_by_the_envelope_and_the_loader(
    bad: object, tmp_path: Path
) -> None:
    with pytest.raises(PreconditionError):
        _envelope().binding_joints(np.zeros(3), threshold=bad)  # type: ignore[arg-type]
    path = tmp_path / "binding_settings.json"
    payload = {"binding_utilisation_threshold": bad if bad != 10**400 else "1e999"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PreconditionError):
        pe.load_binding_threshold(path)


def test_matched_plant_reports_bindings_at_the_configured_threshold() -> None:
    default = _run()
    every = _run(binding_utilisation=_EVERYTHING_BINDS)
    assert not [b for b in default.binding_constraints if b.startswith("envelope:")]
    for name in NAMES:
        assert f"envelope:{name}" in every.binding_constraints
    np.testing.assert_array_equal(default.optimized_controls, every.optimized_controls)


def test_reduced_plant_reports_bindings_at_the_configured_threshold() -> None:
    model = ReducedSwingModel()
    seed = np.zeros((model.n_knots, model.n_joints))
    env = _reduced_envelope()
    default = optimize_impact_targets_in_trust_region(
        model, seed, TrustRegionTargetSpec(envelope=env)
    )
    every = optimize_impact_targets_in_trust_region(
        model,
        seed,
        TrustRegionTargetSpec(envelope=env, binding_utilisation=_EVERYTHING_BINDS),
    )
    assert not [b for b in default.binding_constraints if b.startswith("envelope:")]
    for name in env.names:
        assert f"envelope:{name}:upper" in every.binding_constraints
    np.testing.assert_array_equal(default.optimized_controls, every.optimized_controls)
