"""ADR-0062 P2 call-site rename for the Control Features Registry (#16152).

The registry advertised the v1 name ``compute_zvcf`` as "acceleration with
zero velocities and zero applied control", which is ``zvbl/1`` under ADR-0062,
not the canonical ``zvcf/2``. P2 renames old v1 call sites to ZVBL with no
silent alias. D5 makes callers read the adapter capability before asking for
a counterfactual, so ``compute_zvcf_v2`` is listed as available only when the
engine certifies ``direct_operator`` or ``same_branch``.
"""

from __future__ import annotations

import numpy as np
import pytest
from src.shared.python.control_features_registry import ControlFeaturesRegistry
from src.shared.python.simulation_backends.zvcf_v2 import AdapterCapability

pytestmark = pytest.mark.unit

_N = 2


class _CounterfactualEngine:
    """Minimal engine double exposing the ADR-0062 counterfactual surface."""

    model_name = "counterfactual-double"

    def __init__(self, capability: object) -> None:
        self._capability = capability

    def counterfactual_capability(self) -> object:
        return self._capability

    def compute_zvbl(self, q: np.ndarray) -> np.ndarray:
        return -np.asarray(q, dtype=float)

    def compute_zvcf(self, q: np.ndarray) -> np.ndarray:  # legacy v1 name
        return self.compute_zvbl(q)

    def compute_zvcf_v2(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        return 0.5 * np.asarray(tau, dtype=float)


class _LegacyOnlyEngine:
    """Engine that only has the v1 method and no capability declaration."""

    model_name = "legacy-only"

    def compute_zvcf(self, q: np.ndarray) -> np.ndarray:
        return np.zeros(_N)

    def compute_zvcf_v2(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        return np.zeros(_N)


def _registry(engine: object) -> ControlFeaturesRegistry:
    return ControlFeaturesRegistry(engine)  # type: ignore[arg-type]


def _names(registry: ControlFeaturesRegistry) -> set[str]:
    return {f["name"] for f in registry.list_features()}


def test_v1_compute_zvcf_is_not_advertised() -> None:
    registry = _registry(_CounterfactualEngine(AdapterCapability.DIRECT_OPERATOR))
    assert "compute_zvcf" not in _names(registry)
    assert registry.get_feature("compute_zvcf") is None


def test_static_baseline_is_registered_as_zvbl() -> None:
    feature = _registry(
        _CounterfactualEngine(AdapterCapability.UNSUPPORTED)
    ).get_feature("compute_zvbl")
    assert feature is not None
    assert feature["available"] is True
    assert feature["category"] == "counterfactual"
    assert "zvbl/1" in feature["description"]
    assert "a(q, 0, 0)" in feature["description"]
    assert [a["name"] for a in feature["arg_specs"]] == ["q"]


def test_zvcf_v2_descriptor_states_the_canonical_definition() -> None:
    feature = _registry(
        _CounterfactualEngine(AdapterCapability.DIRECT_OPERATOR)
    ).get_feature("compute_zvcf_v2")
    assert feature is not None
    assert "zvcf/2" in feature["description"]
    assert "a(q, v, tau) - a(q, v, 0)" in feature["description"]
    assert [a["name"] for a in feature["arg_specs"]] == ["q", "v", "tau"]


@pytest.mark.parametrize(
    ("capability", "available"),
    [
        (AdapterCapability.DIRECT_OPERATOR, True),
        (AdapterCapability.SAME_BRANCH, True),
        (AdapterCapability.UNSUPPORTED, False),
    ],
)
def test_zvcf_v2_availability_follows_declared_capability(
    capability: AdapterCapability, available: bool
) -> None:
    registry = _registry(_CounterfactualEngine(capability))
    assert registry.is_available("compute_zvcf_v2") is available


def test_zvcf_v2_is_unavailable_without_a_capability_declaration() -> None:
    registry = _registry(_LegacyOnlyEngine())
    assert registry.is_available("compute_zvcf_v2") is False
    assert registry.is_available("compute_zvbl") is False


def test_zvcf_v2_rejects_a_malformed_capability_declaration() -> None:
    with pytest.raises(TypeError, match="counterfactual_capability"):
        _registry(_CounterfactualEngine("direct_operator"))


def test_unsupported_zvcf_v2_execution_fails_closed() -> None:
    registry = _registry(_CounterfactualEngine(AdapterCapability.UNSUPPORTED))
    with pytest.raises(RuntimeError, match="not available"):
        registry.execute(
            "compute_zvcf_v2", q=np.zeros(_N), v=np.zeros(_N), tau=np.ones(_N)
        )


def test_certified_zvcf_v2_executes_through_the_engine() -> None:
    registry = _registry(_CounterfactualEngine(AdapterCapability.SAME_BRANCH))
    result = registry.execute(
        "compute_zvcf_v2", q=np.zeros(_N), v=np.zeros(_N), tau=np.array([2.0, -4.0])
    )
    assert result == {"type": "ndarray", "shape": [_N], "data": [1.0, -2.0]}
