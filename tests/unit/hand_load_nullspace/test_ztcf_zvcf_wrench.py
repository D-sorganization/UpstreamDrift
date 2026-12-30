import ast
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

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


NON_FINITE = (float("nan"), float("inf"), -float("inf"))


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("name", ["grip_origin_m", "force_n", "moment_nm"])
def test_non_finite_wrench(name: str, bad: float) -> None:
    m = build()
    vector = (0.0, bad, 0.0)
    changes: dict[str, Any] = {name: vector}
    with pytest.raises(Error, match="NON_FINITE"):
        replace(m.w_full, **changes)
    object.__setattr__(m.w_full, name, vector)
    with pytest.raises(Error, match="NON_FINITE"):
        wp.verify_wrench_manifest(m)


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize(
    "name",
    [
        "grip_origin_m",
        "r_lead_m",
        "f_lead_n",
        "tau_lead_couple_nm",
        "r_trail_m",
        "f_trail_n",
        "tau_trail_couple_nm",
    ],
)
def test_non_finite_allocation(name: str, bad: float) -> None:
    hands = _baseline_fixture()[-1]
    changes: dict[str, Any] = {name: (0.0, 0.0, bad)}
    with pytest.raises(Error, match="NON_FINITE"):
        replace(hands, **changes)


@pytest.mark.parametrize("bad", NON_FINITE)
def test_non_finite_metadata(bad: float) -> None:
    metadata = {"samples": [{"value": bad}]}
    m = build()
    hands = _baseline_fixture()[-1]
    with pytest.raises(Error, match="NON_FINITE"):
        replace(hands, metadata=metadata)
    with pytest.raises(Error, match="NON_FINITE"):
        replace(m, metadata=metadata)
    object.__setattr__(m, "metadata", metadata)
    with pytest.raises(Error, match="NON_FINITE"):
        wp.verify_wrench_manifest(m)


@pytest.mark.parametrize("bad", NON_FINITE)
def test_non_finite_geometry_rejected_before_arithmetic(bad: float) -> None:
    m = build()
    vector = (bad, 0.0, 0.0)
    # Later output validation must not mask missing input checks.
    with patch.object(np, "subtract", wraps=np.subtract) as subtract:
        with pytest.raises(Error, match="NON_FINITE"):
            wp.transport_wrench(m.w_full, "shifted", vector)
        subtract.assert_not_called()
    with patch.object(math, "hypot", wraps=math.hypot) as hypot:
        with pytest.raises(Error, match="NON_FINITE"):
            build(release_axis=vector)
        hypot.assert_not_called()
    with patch.object(math, "hypot", wraps=math.hypot) as hypot:
        with pytest.raises(Error, match="NON_FINITE"):
            wp.verify_wrench_manifest(replace(m, release_axis_unit=vector))
        hypot.assert_not_called()
    with pytest.raises(Error, match="NON_FINITE"):
        replace(m, grip_origin_m=vector)
    object.__setattr__(m, "grip_origin_m", vector)
    with pytest.raises(Error, match="NON_FINITE"):
        wp.verify_wrench_manifest(m)


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize(
    "name", ["m_release_nm", "force_residual_n", "moment_residual_nm"]
)
def test_non_finite_stored_evidence(name: str, bad: float) -> None:
    changes: dict[str, Any] = {name: bad}
    forged = replace(build(), **changes)
    with pytest.raises(Error, match="NON_FINITE"):
        wp.verify_wrench_manifest(forged)


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("name", wp.WrenchClosureTolerances.__slots__)
def test_non_finite_tolerances(name: str, bad: float) -> None:
    with pytest.raises(Error, match="NON_FINITE"):
        wp.WrenchClosureTolerances(**{name: bad})
    m = build()
    changes: dict[str, Any] = {name: bad}
    with pytest.raises(Error, match="NON_FINITE"):
        wp.verify_wrench_manifest(replace(m, **changes))
    if name.endswith("rtol"):
        with pytest.raises(Error, match="NON_FINITE"):
            wp.verify_wrench_manifest(m, **{name: bad})


def test_forged_couple_split_with_unchanged_total_rejected() -> None:
    m = build()
    forged = replace(m, two_hand=replace(m.two_hand, moment_from_couples_nm=ZERO))
    with pytest.raises(Error, match="FORGED_MANIFEST"):
        wp.verify_wrench_manifest(forged)


def test_overflowing_scale_with_zero_residual_rejected() -> None:
    big = (1.3e308, 1.3e308, 0.0)
    hands = wp.TwoHandWrenchAllocation(
        "o", ZERO, ZERO, big, X, ZERO, ZERO, Z, build().provenance
    )
    with pytest.raises(Error, match="NON_FINITE"):
        build(
            w_full=W("o", ZERO, big, (1.0, 0.0, 2.0)),
            w_ztcf=W("o", ZERO, big, Z),
            w_zvcf=W("o", ZERO, ZERO, X),
            w_gravity=W("o", ZERO, ZERO, Z),
            allocation=hands,
        )


def test_overflowing_residual_with_finite_scale_rejected() -> None:
    # Opposite forces have finite norms but their distance overflows.
    with pytest.raises(Error, match="NON_FINITE"):
        build(
            w_full=W("o", ZERO, (-1e308, 0.0, 0.0), ZERO),
            w_ztcf=W("o", ZERO, (1e308, 0.0, 0.0), ZERO),
        )


ORIGIN_ID = "grip_midpoint"
ORIGIN_M = (0.0, 0.0, 0.0)


def _baseline_fixture() -> tuple[
    wp.Wrench6D, wp.Wrench6D, wp.Wrench6D, wp.Wrench6D, wp.TwoHandWrenchAllocation
]:
    w_ztcf = wp.Wrench6D(ORIGIN_ID, ORIGIN_M, (20.0, 2.0, 15.0), (1.5, 0.75, 0.4))
    w_zvcf = wp.Wrench6D(ORIGIN_ID, ORIGIN_M, (30.0, 3.0, 35.0), (2.0, 1.0, 0.6))
    w_grav = wp.Wrench6D(ORIGIN_ID, ORIGIN_M, (0.0, 0.0, -3.04), (0.0, 2.5, 0.0))
    w_full = wp.Wrench6D(ORIGIN_ID, ORIGIN_M, (50.0, 5.0, 46.96), (3.5, 4.25, 1.0))
    prov = wp.AllocationProvenance(
        wp.LoadProvenance.MODELED_COUNTERFACTUAL, "min_norm_nullspace_qp"
    )
    alloc = wp.TwoHandWrenchAllocation(
        ORIGIN_ID,
        ORIGIN_M,
        (0.0, 0.0, 0.1),
        (30.0, -10.0, 40.0),
        (1.5, -0.5, 0.25),
        (0.0, 0.0, -0.1),
        (20.0, 15.0, 10.0),
        (-0.5, 1.25, 0.75),
        prov,
        {"swing_id": "sw_001", "frame_idx": 42},
    )
    return w_full, w_ztcf, w_zvcf, w_grav, alloc


def test_additive_closure_two_hand_split_and_manifest() -> None:
    w_full, w_ztcf, w_zvcf, w_grav, alloc = _baseline_fixture()
    recon = wp.reconstruct_two_hand_wrench(alloc)
    np.testing.assert_allclose(recon.net_force_n, (50.0, 5.0, 50.0), atol=1e-12)
    np.testing.assert_allclose(recon.moment_from_forces_nm, (2.5, 1.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(
        recon.moment_from_couples_nm, (1.0, 0.75, 1.0), atol=1e-12
    )
    np.testing.assert_allclose(recon.total_moment_nm, (3.5, 1.75, 1.0), atol=1e-12)

    manifest = wp.verify_and_build_wrench_manifest(
        w_full=w_full,
        w_ztcf=w_ztcf,
        w_zvcf=w_zvcf,
        w_gravity=w_grav,
        allocation=alloc,
        release_axis=(0.0, 1.0, 0.0),
    )
    assert manifest.force_residual_n <= 1e-12
    assert manifest.moment_residual_nm <= 1e-12
    # Full-wrench (gravity-inclusive) moment, not the 1.75 N m the hands supply.
    assert manifest.m_release_nm == pytest.approx(4.25, abs=1e-12)
    assert manifest.two_hand.total_moment_nm[1] == pytest.approx(1.75, abs=1e-12)
    assert manifest.provenance.label is wp.LoadProvenance.MODELED_COUNTERFACTUAL
    assert manifest.provenance.solver_name == "min_norm_nullspace_qp"

    payload = manifest.to_manifest_dict()
    assert payload["w_gravity"]["force_n"] == [0.0, 0.0, -3.04]
    assert payload["m_release_nm"] == pytest.approx(4.25, abs=1e-12)
    assert payload["provenance"]["label"] == "MODELED_COUNTERFACTUAL"
    assert json.dumps(payload, allow_nan=False, sort_keys=True)


def test_moment_arm_transport_invariance_and_covariance() -> None:
    w_full, *_ = _baseline_fixture()
    shifted = wp.transport_wrench(w_full, "grip_butt", (0.0, 0.0, 0.20))
    np.testing.assert_allclose(shifted.force_n, w_full.force_n, atol=1e-12)
    np.testing.assert_allclose(shifted.moment_nm, (4.5, -5.75, 1.0), atol=1e-12)
    round_trip = wp.transport_wrench(shifted, ORIGIN_ID, ORIGIN_M)
    np.testing.assert_allclose(round_trip.moment_nm, w_full.moment_nm, atol=1e-12)


def test_rejects_mismatched_origin_and_bad_tolerances() -> None:
    w_full, w_ztcf, w_zvcf, w_grav, alloc = _baseline_fixture()

    for bad, tol, code in [
        (replace(w_ztcf, grip_origin_id="hosel"), 1e-6, "ORIGIN_MISMATCH"),
        (replace(w_ztcf, force_n=ORIGIN_M), 1e-6, "CLOSURE_RESIDUAL"),
        (replace(w_ztcf, moment_nm=ORIGIN_M), 1e-6, "CLOSURE_RESIDUAL"),
        (w_ztcf, 0.0, "INVALID_TOLERANCE"),
        (w_ztcf, -1e-6, "INVALID_TOLERANCE"),
    ]:
        with pytest.raises(wp.WrenchContractError, match=code):
            wp.verify_and_build_wrench_manifest(
                w_full=w_full,
                w_ztcf=bad,
                w_zvcf=w_zvcf,
                w_gravity=w_grav,
                allocation=alloc,
                release_axis=(0.0, 1.0, 0.0),
                tolerances=wp.WrenchClosureTolerances(force_tol_n=tol),
            )


def test_rejects_unknown_provenance_unmeasured_actual_and_cyclic_metadata() -> None:
    with pytest.raises(wp.WrenchContractError) as exc_unknown:
        wp.AllocationProvenance("ASSUMED", "qp")  # type: ignore[arg-type]
    assert exc_unknown.value.code == "INVALID_PROVENANCE"

    with pytest.raises(wp.WrenchContractError) as exc_sensor:
        wp.AllocationProvenance(wp.LoadProvenance.MEASURED_ACTUAL, "sensor_ingest")
    assert exc_sensor.value.code == "INVALID_PROVENANCE"

    measured = wp.AllocationProvenance(
        wp.LoadProvenance.MEASURED_ACTUAL, "sensor_ingest", "grip_lc_01"
    )
    assert measured.sensor_evidence_id == "grip_lc_01"

    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    *_, alloc = _baseline_fixture()
    with pytest.raises(wp.WrenchContractError) as exc_cycle:
        replace(alloc, metadata=cyclic)
    assert exc_cycle.value.code == "METADATA_CYCLE_OR_DEPTH"


def _scale_vec(v: wp.Vec, s: float) -> wp.Vec:
    return (v[0] * s, v[1] * s, v[2] * s)


def _scale_wrench(w: wp.Wrench6D, s: float) -> wp.Wrench6D:
    return replace(
        w, force_n=_scale_vec(w.force_n, s), moment_nm=_scale_vec(w.moment_nm, s)
    )


def test_verify_wrench_manifest_recomputes_and_rejects_forged_records() -> None:
    w_full, w_ztcf, w_zvcf, w_grav, alloc = _baseline_fixture()
    manifest = wp.verify_and_build_wrench_manifest(
        w_full=w_full,
        w_ztcf=w_ztcf,
        w_zvcf=w_zvcf,
        w_gravity=w_grav,
        allocation=alloc,
        release_axis=(0.0, 1.0, 0.0),
    )
    assert wp.verify_wrench_manifest(manifest) == manifest
    for forged in [
        replace(
            manifest, w_ztcf=replace(w_ztcf, force_n=ORIGIN_M), force_residual_n=0.0
        ),
        replace(manifest, m_release_nm=99.0),
        replace(
            manifest, two_hand=replace(manifest.two_hand, total_moment_nm=ORIGIN_M)
        ),
    ]:
        with pytest.raises(wp.WrenchContractError, match="FORGED_MANIFEST"):
            wp.verify_wrench_manifest(forged)


def test_verify_wrench_manifest_round_trips_non_default_rtol() -> None:
    w_full, w_ztcf, w_zvcf, w_grav, alloc = _baseline_fixture()
    s = 1e6
    s_full = _scale_wrench(w_full, s)
    s_full = replace(
        s_full,
        force_n=(s_full.force_n[0] + 1.0, s_full.force_n[1], s_full.force_n[2]),
        moment_nm=(
            s_full.moment_nm[0] + 0.25,
            s_full.moment_nm[1],
            s_full.moment_nm[2],
        ),
    )
    s_alloc = replace(
        alloc,
        f_lead_n=_scale_vec(alloc.f_lead_n, s),
        tau_lead_couple_nm=_scale_vec(alloc.tau_lead_couple_nm, s),
        f_trail_n=_scale_vec(alloc.f_trail_n, s),
        tau_trail_couple_nm=_scale_vec(alloc.tau_trail_couple_nm, s),
    )
    manifest = wp.verify_and_build_wrench_manifest(
        w_full=s_full,
        w_ztcf=_scale_wrench(w_ztcf, s),
        w_zvcf=_scale_wrench(w_zvcf, s),
        w_gravity=_scale_wrench(w_grav, s),
        allocation=s_alloc,
        release_axis=(0.0, 1.0, 0.0),
        tolerances=wp.WrenchClosureTolerances(
            force_tol_n=1e-6,
            moment_tol_nm=1e-6,
            force_rtol=1e-7,
            moment_rtol=1e-7,
        ),
    )
    assert manifest.force_rtol == pytest.approx(1e-7)
    assert manifest.moment_rtol == pytest.approx(1e-7)
    payload = manifest.to_manifest_dict()
    assert payload["force_rtol"] == pytest.approx(1e-7)
    assert payload["moment_rtol"] == pytest.approx(1e-7)
    assert wp.verify_wrench_manifest(manifest) == manifest

    with pytest.raises(wp.WrenchContractError, match="FORGED_MANIFEST"):
        wp.verify_wrench_manifest(manifest, force_rtol=1e-9)
    with pytest.raises(wp.WrenchContractError, match="FORGED_MANIFEST"):
        wp.verify_wrench_manifest(manifest, moment_rtol=1e-9)

    for bad_field, bad_val, expected_code in [
        ("force_rtol", True, "BOOL_NUMERIC"),
        ("moment_rtol", float("nan"), "NON_FINITE"),
        ("force_rtol", float("inf"), "NON_FINITE"),
        ("moment_rtol", -1e-9, "INVALID_TOLERANCE"),
        ("force_rtol", "1e-7", "INVALID_NUMBER"),
    ]:
        forged_rtol = replace(manifest, **{bad_field: bad_val})  # type: ignore[arg-type]
        with pytest.raises(wp.WrenchContractError) as exc_info:
            wp.verify_wrench_manifest(forged_rtol)
        assert exc_info.value.code == expected_code


def _baseline_manifest() -> wp.WrenchDecompositionManifest:
    w_full, w_ztcf, w_zvcf, w_grav, alloc = _baseline_fixture()
    return wp.verify_and_build_wrench_manifest(
        w_full=w_full,
        w_ztcf=w_ztcf,
        w_zvcf=w_zvcf,
        w_gravity=w_grav,
        allocation=alloc,
        release_axis=(0.0, 1.0, 0.0),
    )


def test_verify_rejects_hand_loads_that_bypass_the_validated_type() -> None:
    manifest = _baseline_manifest()
    unvalidated = SimpleNamespace(
        net_force_n=(float("nan"),) * 3,
        moment_from_forces_nm=manifest.two_hand.moment_from_forces_nm,
        moment_from_couples_nm=manifest.two_hand.moment_from_couples_nm,
        total_moment_nm=manifest.two_hand.total_moment_nm,
    )
    for forged in (unvalidated, None):
        with pytest.raises(wp.WrenchContractError, match="FORGED_MANIFEST"):
            wp.verify_wrench_manifest(replace(manifest, two_hand=forged))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, "x", {"label": "MEASURED_ACTUAL"}])
def test_builder_and_verifier_require_allocation_provenance(bad: object) -> None:
    manifest = _baseline_manifest()
    with pytest.raises(wp.WrenchContractError) as exc_verify:
        wp.verify_wrench_manifest(replace(manifest, provenance=bad))  # type: ignore[arg-type]
    assert exc_verify.value.code == "INVALID_PROVENANCE"

    w_full, w_ztcf, w_zvcf, w_grav, alloc = _baseline_fixture()
    object.__setattr__(alloc, "provenance", bad)
    with pytest.raises(wp.WrenchContractError) as exc_build:
        wp.verify_and_build_wrench_manifest(
            w_full=w_full,
            w_ztcf=w_ztcf,
            w_zvcf=w_zvcf,
            w_gravity=w_grav,
            allocation=alloc,
            release_axis=(0.0, 1.0, 0.0),
        )
    assert exc_build.value.code == "INVALID_PROVENANCE"


def test_closure_tolerances_reject_bool_non_finite_and_out_of_range() -> None:
    for kwargs, code in [
        ({"force_tol_n": True}, "BOOL_NUMERIC"),
        ({"moment_rtol": float("nan")}, "NON_FINITE"),
        ({"force_rtol": float("inf")}, "NON_FINITE"),
        ({"force_tol_n": 0.0}, "INVALID_TOLERANCE"),
        ({"moment_tol_nm": -1e-6}, "INVALID_TOLERANCE"),
        ({"force_rtol": -1e-9}, "INVALID_TOLERANCE"),
        ({"moment_rtol": "1e-9"}, "INVALID_NUMBER"),
    ]:
        with pytest.raises(wp.WrenchContractError) as exc_info:
            wp.WrenchClosureTolerances(**kwargs)  # type: ignore[arg-type]
        assert exc_info.value.code == code


def test_public_functions_have_docstrings() -> None:
    for name in (
        "transport_wrench",
        "reconstruct_two_hand_wrench",
        "verify_and_build_wrench_manifest",
        "verify_wrench_manifest",
    ):
        assert getattr(wp, name).__doc__, name
    assert wp.WrenchDecompositionManifest.to_manifest_dict.__doc__


def test_source_module_has_zero_bare_asserts_and_zero_prints() -> None:
    nodes = list(ast.walk(ast.parse(Path(wp.__file__).read_text(encoding="utf-8"))))
    assert not any(isinstance(n, ast.Assert) for n in nodes)
    assert not any(
        isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
        for n in nodes
    )


def test_scaled_force_residual_with_default_relative_tolerance() -> None:
    m = build()
    big = (5e7, 0.0, 0.0)
    hands = wp.TwoHandWrenchAllocation(
        "o", ZERO, ZERO, big, X, ZERO, ZERO, Z, m.provenance
    )
    scaled = build(
        w_full=replace(m.w_full, force_n=(5e7 + 0.01, 0.0, -1.0)),
        w_ztcf=replace(m.w_ztcf, force_n=big),
        w_zvcf=replace(m.w_zvcf, force_n=ZERO),
        allocation=hands,
    )
    assert scaled.force_residual_n == pytest.approx(0.01, rel=1e-6)


def test_invalid_frame_and_metadata_key_rejected_at_construction() -> None:
    with pytest.raises(Error, match="INVALID_FRAME"):
        W("o", ZERO, ZERO, ZERO, frame_id="y_up")
    hands = _baseline_fixture()[-1]
    with pytest.raises(Error, match="INVALID_METADATA"):
        replace(hands, metadata={1: "bad"})  # type: ignore[dict-item]
