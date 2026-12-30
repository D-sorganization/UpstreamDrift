from dataclasses import replace
from typing import Any

import pytest
from src.shared.python.hand_load_nullspace import ztcf_zvcf_wrench as wp

pytestmark = pytest.mark.unit
ZERO = (0.0, 0.0, 0.0)
X = (1.0, 0.0, 0.0)
Y = (0.0, 1.0, 0.0)
Z = (0.0, 0.0, 1.0)
W = wp.Wrench6D
Error = wp.WrenchContractError


def build(**changes: Any) -> wp.WrenchDecompositionManifest:
    prov = wp.AllocationProvenance(wp.LoadProvenance.MODELED_COUNTERFACTUAL, "qp")
    hands = wp.TwoHandWrenchAllocation("o", ZERO, X, Y, X, ZERO, X, ZERO, prov)
    args: dict[str, Any] = {
        "w_full": W("o", ZERO, (1.0, 1.0, -1.0), (1.0, 0.0, 2.0)),
        "w_ztcf": W("o", ZERO, Y, Z),
        "w_zvcf": W("o", ZERO, X, X),
        "w_gravity": W("o", ZERO, (0.0, 0.0, -1.0), Z),
        "allocation": hands,
        "release_axis": Z,
    }
    return wp.verify_and_build_wrench_manifest(**(args | changes))


def test_closure() -> None:
    m = wp.verify_wrench_manifest(build())
    assert m.two_hand.moment_from_forces_nm == Z
    assert m.two_hand.moment_from_couples_nm == X
    assert m.m_release_nm == 2
    assert m.to_manifest_dict()["provenance"]["solver_name"] == "qp"
    shifted = wp.transport_wrench(m.w_ztcf, "x", X)
    assert shifted.moment_nm == ZERO
    assert wp.transport_wrench(shifted, "o", ZERO) == m.w_ztcf
    with pytest.raises(Error, match="ORIGIN_MISMATCH"):
        build(w_ztcf=shifted)
    with pytest.raises(Error):
        wp.AllocationProvenance(wp.LoadProvenance.MEASURED_ACTUAL, "qp")
    with pytest.raises(Error):
        wp.transport_wrench(object(), "x", ZERO)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["force_n", "moment_nm"])
def test_residual(name: str) -> None:
    full = build().w_full
    if name == "force_n":
        bad = replace(full, force_n=(1.00001, 1.0, -1.0))
    else:
        bad = replace(full, moment_nm=(1.00001, 0.0, 2.0))
    with pytest.raises(Error, match="CLOSURE_RESIDUAL"):
        build(w_full=bad)
    t = wp.WrenchClosureTolerances(force_rtol=1e-4, moment_rtol=1e-4)
    m = wp.verify_wrench_manifest(build(w_full=bad, tolerances=t))
    with pytest.raises(Error):
        wp.verify_wrench_manifest(m, force_rtol=0, moment_rtol=0)


@pytest.mark.parametrize(
    "field", ["force_tol_n", "moment_tol_nm", "force_rtol", "moment_rtol"]
)
@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), 1e12])
def test_policy(field: str, value: float) -> None:
    with pytest.raises(Error):
        wp.WrenchClosureTolerances(**{field: value})
    m = build()
    object.__setattr__(m, field, value)
    with pytest.raises(Error):
        wp.verify_wrench_manifest(m)


@pytest.mark.parametrize(
    "field",
    [
        "w_full",
        "w_ztcf",
        "w_zvcf",
        "w_gravity",
        "two_hand",
        "provenance",
        "m_release_nm",
        "moment_residual_nm",
        "force_residual_n",
    ],
)
def test_forgery(field: str) -> None:
    m = build()
    object.__setattr__(m, field, 99)
    with pytest.raises(Error):
        wp.verify_wrench_manifest(m)


def test_metadata() -> None:
    m = replace(build(), metadata={"items": [{"x": 1}]})
    with pytest.raises(TypeError):
        m.metadata["items"][0]["x"] = 2
    assert m.to_manifest_dict()["metadata"] == {"items": [{"x": 1}]}
    cycle: dict[str, Any] = {}
    cycle["self"] = cycle
    for bad in (cycle, {1: True}, {"x": float("nan")}):
        object.__setattr__(m, "metadata", bad)
        with pytest.raises(Error):
            wp.verify_wrench_manifest(m)
