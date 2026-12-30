import ast
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.hand_load_nullspace import ztcf_zvcf_wrench as wp

check = np.testing.assert_allclose
pytestmark = pytest.mark.unit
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
    check(recon.net_force_n, (50.0, 5.0, 50.0), atol=1e-12)
    check(recon.moment_from_forces_nm, (2.5, 1.0, 0.0), atol=1e-12)
    check(recon.moment_from_couples_nm, (1.0, 0.75, 1.0), atol=1e-12)
    check(recon.total_moment_nm, (3.5, 1.75, 1.0), atol=1e-12)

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
    check(shifted.force_n, w_full.force_n, atol=1e-12)
    check(shifted.moment_nm, (4.5, -5.75, 1.0), atol=1e-12)
    round_trip = wp.transport_wrench(shifted, ORIGIN_ID, ORIGIN_M)
    check(round_trip.moment_nm, w_full.moment_nm, atol=1e-12)


@pytest.mark.parametrize(
    ("bad_force", "expected_code"),
    [
        ((True, 0.0, 0.0), "BOOL_NUMERIC"),
        ((np.bool_(False), 0.0, 0.0), "BOOL_NUMERIC"),
        ((float("nan"), 0.0, 0.0), "NON_FINITE"),
        ((float("inf"), 0.0, 0.0), "NON_FINITE"),
        ((10**400, 0.0, 0.0), "NON_FINITE"),
    ],
)
def test_rejects_bool_and_non_finite_wrench_components(
    bad_force: tuple[object, ...], expected_code: str
) -> None:
    with pytest.raises(wp.WrenchContractError) as exc_info:
        wp.Wrench6D(ORIGIN_ID, ORIGIN_M, bad_force, (0.0, 0.0, 0.0))  # type: ignore[arg-type]
    assert exc_info.value.code == expected_code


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


def test_relative_tolerance_scaling_and_validation_edge_cases() -> None:
    w_full, w_ztcf, w_zvcf, w_grav, alloc = _baseline_fixture()
    s = 1e6
    s_full = _scale_wrench(w_full, s)
    s_full = replace(
        s_full, force_n=(s_full.force_n[0] + 0.01, s_full.force_n[1], s_full.force_n[2])
    )
    s_alloc = replace(
        alloc,
        f_lead_n=_scale_vec(alloc.f_lead_n, s),
        tau_lead_couple_nm=_scale_vec(alloc.tau_lead_couple_nm, s),
        f_trail_n=_scale_vec(alloc.f_trail_n, s),
        tau_trail_couple_nm=_scale_vec(alloc.tau_trail_couple_nm, s),
    )
    m_scaled = wp.verify_and_build_wrench_manifest(
        w_full=s_full,
        w_ztcf=_scale_wrench(w_ztcf, s),
        w_zvcf=_scale_wrench(w_zvcf, s),
        w_gravity=_scale_wrench(w_grav, s),
        allocation=s_alloc,
        release_axis=(0.0, 1.0, 0.0),
        tolerances=wp.WrenchClosureTolerances(force_tol_n=1e-6, force_rtol=1e-9),
    )
    assert m_scaled.force_residual_n == pytest.approx(0.01, rel=1e-6)
    with pytest.raises(wp.WrenchContractError, match="INVALID_TOLERANCE"):
        wp.verify_and_build_wrench_manifest(
            w_full=w_full,
            w_ztcf=w_ztcf,
            w_zvcf=w_zvcf,
            w_gravity=w_grav,
            allocation=alloc,
            release_axis=(0.0, 1.0, 0.0),
            tolerances=wp.WrenchClosureTolerances(force_rtol=-1e-9),
        )
    for bad_call in [
        lambda: wp.Wrench6D(ORIGIN_ID, ORIGIN_M, ("1.0", 0.0, 0.0), ORIGIN_M),  # type: ignore[arg-type]
        lambda: wp.Wrench6D(ORIGIN_ID, ORIGIN_M, (1.0, 2.0), ORIGIN_M),  # type: ignore[arg-type]
        lambda: wp.Wrench6D(ORIGIN_ID, ORIGIN_M, ORIGIN_M, ORIGIN_M, frame_id="y_up"),
        lambda: replace(alloc, metadata={1: "bad"}),  # type: ignore[dict-item]
        lambda: wp.verify_and_build_wrench_manifest(
            w_full=w_full,
            w_ztcf=w_ztcf,
            w_zvcf=w_zvcf,
            w_gravity=w_grav,
            allocation=alloc,
            release_axis=ORIGIN_M,
        ),
    ]:
        with pytest.raises(wp.WrenchContractError):
            bad_call()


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


@pytest.mark.parametrize(
    "vector",
    [
        "net_force_n",
        "moment_from_forces_nm",
        "moment_from_couples_nm",
        "total_moment_nm",
    ],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_hand_loads_cannot_reach_a_verified_manifest(
    vector: str, bad: float
) -> None:
    manifest = _baseline_manifest()
    with pytest.raises(wp.WrenchContractError) as exc_info:
        wp.verify_wrench_manifest(
            replace(
                manifest, two_hand=replace(manifest.two_hand, **{vector: (bad,) * 3})
            )
        )
    assert exc_info.value.code == "NON_FINITE"


def test_overflowing_closure_residual_is_rejected_not_scaled_away() -> None:
    _, _, _, _, alloc = _baseline_fixture()
    zero = wp.Wrench6D(ORIGIN_ID, ORIGIN_M, ORIGIN_M, ORIGIN_M)
    huge = replace(alloc, r_lead_m=ORIGIN_M, f_lead_n=(1.3e308, 1.3e308, 0.0))
    with pytest.raises(wp.WrenchContractError) as exc_info:
        wp.verify_and_build_wrench_manifest(
            w_full=zero,
            w_ztcf=zero,
            w_zvcf=zero,
            w_gravity=zero,
            allocation=huge,
            release_axis=(0.0, 1.0, 0.0),
        )
    assert exc_info.value.code == "NON_FINITE"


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
