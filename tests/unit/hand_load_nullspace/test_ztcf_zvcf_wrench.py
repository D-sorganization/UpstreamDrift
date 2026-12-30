from dataclasses import replace
from typing import Any

import numpy as np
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


def test_closure_transport_and_axis_normalization() -> None:
    m = wp.verify_wrench_manifest(build(release_axis=(0.0, 0.0, 2.0)))
    assert m.release_axis_unit == Z
    assert m.two_hand.moment_from_forces_nm == Z
    assert m.two_hand.moment_from_couples_nm == X
    assert m.m_release_nm == 2
    assert m.to_manifest_dict()["provenance"]["solver_name"] == "qp"
    shifted = wp.transport_wrench(m.w_ztcf, "x", X)
    assert shifted.moment_nm == ZERO
    assert wp.transport_wrench(shifted, "o", ZERO) == m.w_ztcf
    with pytest.raises(Error, match="ORIGIN_MISMATCH"):
        build(w_ztcf=shifted)
    with pytest.raises(Error, match="DEGENERATE_AXIS"):
        build(release_axis=ZERO)
    with pytest.raises(Error):
        wp.transport_wrench(object(), "x", ZERO)  # type: ignore[arg-type]


def test_both_hands_contribute_about_an_offset_origin() -> None:
    prov = wp.AllocationProvenance(wp.LoadProvenance.MODELED_COUNTERFACTUAL, "qp")
    hands = wp.TwoHandWrenchAllocation(
        "o", Y, (1.0, 0.0, 1.0), X, (0.0, 0.0, 3.0), (1.0, 2.0, 0.0), Z, X, prov
    )
    r = wp.reconstruct_two_hand_wrench(hands)
    assert r.net_force_n == (1.0, 0.0, 1.0)
    assert r.moment_from_forces_nm == (1.0, 0.0, 1.0)
    assert r.moment_from_couples_nm == (1.0, 0.0, 3.0)
    assert r.total_moment_nm == (2.0, 0.0, 4.0)


@pytest.mark.parametrize("name", ["force_n", "moment_nm"])
def test_residual_and_relative_tolerance(name: str) -> None:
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


def test_hands_versus_grip_closure_mismatch_rejected() -> None:
    prov = wp.AllocationProvenance(wp.LoadProvenance.MODELED_COUNTERFACTUAL, "qp")
    bad_hands = wp.TwoHandWrenchAllocation(
        "o", ZERO, X, Y, (2.0, 0.0, 0.0), ZERO, X, ZERO, prov
    )
    with pytest.raises(Error, match="CLOSURE_RESIDUAL"):
        build(allocation=bad_hands)


def test_overflowing_closure_is_rejected() -> None:
    prov = wp.AllocationProvenance(wp.LoadProvenance.MODELED_COUNTERFACTUAL, "qp")
    big = (1.3e308, 1.3e308, 0.0)
    hands = wp.TwoHandWrenchAllocation("o", ZERO, ZERO, big, X, ZERO, X, ZERO, prov)
    with pytest.raises(Error, match="NON_FINITE"):
        build(allocation=hands)


@pytest.mark.parametrize("name", wp.TwoHandReconstruction.__slots__)
@pytest.mark.parametrize(
    ("bad", "code"),
    [
        (float("nan"), "NON_FINITE"),
        (float("inf"), "NON_FINITE"),
        (-float("inf"), "NON_FINITE"),
        (True, "BOOL_NUMERIC"),
        ("1.0", "INVALID_NUMBER"),
    ],
)
def test_invalid_hand_loads_rejected_in_constructor_and_verifier(
    name: str, bad: Any, code: str
) -> None:
    with pytest.raises(Error, match=code):
        replace(build().two_hand, **{name: (bad, 0.0, 0.0)})
    m = build()
    object.__setattr__(m.two_hand, name, (bad, 0.0, 0.0))
    with pytest.raises(Error, match=code):
        wp.verify_wrench_manifest(m)


@pytest.mark.parametrize(
    ("bad_vec", "code"),
    [
        ((True, 0.0, 0.0), "BOOL_NUMERIC"),
        ((np.bool_(False), 0.0, 0.0), "BOOL_NUMERIC"),
        ((float("nan"), 0.0, 0.0), "NON_FINITE"),
        ((float("inf"), 0.0, 0.0), "NON_FINITE"),
        ((10**400, 0.0, 0.0), "NON_FINITE"),
        (("1.0", 0.0, 0.0), "INVALID_NUMBER"),
        ((1.0, 2.0), "INVALID_VECTOR"),
    ],
)
def test_wrench_validation_edge_cases(bad_vec: Any, code: str) -> None:
    with pytest.raises(Error, match=code):
        W("o", ZERO, bad_vec, ZERO)


def test_provenance_validation() -> None:
    measured = wp.AllocationProvenance(
        wp.LoadProvenance.MEASURED_ACTUAL, "sensor", "lc_01"
    )
    assert measured.sensor_evidence_id == "lc_01"
    with pytest.raises(Error, match="INVALID_PROVENANCE"):
        wp.AllocationProvenance(wp.LoadProvenance.MEASURED_ACTUAL, "qp")
    for bad in (None, "x", {"label": "MEASURED_ACTUAL"}):
        m = build()
        object.__setattr__(m, "provenance", bad)
        with pytest.raises(Error, match="INVALID_PROVENANCE"):
            wp.verify_wrench_manifest(m)


@pytest.mark.parametrize(
    "field", ["force_tol_n", "moment_tol_nm", "force_rtol", "moment_rtol"]
)
@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), 1e12, "1e-6"])
def test_policy(field: str, value: Any) -> None:
    with pytest.raises(Error):
        wp.WrenchClosureTolerances(**{field: value})
    m = build()
    object.__setattr__(m, field, value)
    with pytest.raises(Error):
        wp.verify_wrench_manifest(m)


@pytest.mark.parametrize(
    ("target", "attr", "value"),
    [
        ("manifest", "w_full", 99),
        ("manifest", "w_ztcf", 99),
        ("manifest", "w_zvcf", 99),
        ("manifest", "w_gravity", 99),
        ("manifest", "two_hand", 99),
        ("manifest", "provenance", 99),
        ("manifest", "m_release_nm", 99),
        ("manifest", "moment_residual_nm", 99),
        ("manifest", "force_residual_n", 99),
        ("manifest", "release_axis_unit", (2.0, 0.0, 0.0)),
        ("manifest", "grip_origin_m", (float("nan"), 0.0, 0.0)),
        ("w_full", "frame_id", "y_up"),
        ("w_full", "force_n", (float("nan"), 0.0, 0.0)),
    ],
)
def test_forgery(target: str, attr: str, value: Any) -> None:
    m = build()
    obj = m if target == "manifest" else getattr(m, target)
    object.__setattr__(obj, attr, value)
    with pytest.raises(Error):
        wp.verify_wrench_manifest(m)


def test_forged_two_hand_moment_sum_rejected() -> None:
    m = build()
    forged = replace(m, two_hand=replace(m.two_hand, total_moment_nm=ZERO))
    with pytest.raises(Error, match="FORGED_MANIFEST"):
        wp.verify_wrench_manifest(forged)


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
