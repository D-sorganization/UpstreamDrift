"""Failing-first contract tests for the R11b gate (#16921).

Deterministic, offline (--disable-socket), zero-mock, ``python -O`` safe.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math

import numpy as np
import pytest

from src.engines.simscape import r11b_linearized_chain_gate_16921 as gate

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
ev = gate.evaluate_r11b_simscape_chain_gate
_BAD: list[object] = [True, np.bool_(False), math.nan, math.inf, -math.inf, 1e200]
_BAD += [2**53 + 1, np.int64(2**53 + 3)]


def _chain(engine: str, **kw: object) -> gate.R11bChainSpecV1:
    rel = "R2025b" if engine == "simscape" else None
    i3 = ((1e-4, 0.0, 0.0), (0.0, 5e-4, 0.0), (0.0, 0.0, 5e-4))
    v = (engine, "z_up_rh", "SI", rel, "r6_flex_seg", True, (0.5, 0.5), (0.032, 0.032))
    v += ((i3, i3), ((0.0, 1.0, 0.0),) * 2, np.diag([0.04, 0.01]), np.diag([0.16, 0.1]))
    v += (np.diag([100.0, 100.0]), 0.042)
    return dataclasses.replace(gate.R11bChainSpecV1(*v), **kw)


def test_tv01_verified_modal_and_spectral_parity() -> None:
    mj = _chain("mujoco")
    sim = _chain("simscape", tip_deflection_m=0.0432)
    rec = ev(sim, mj, host_r2025b_available=True)
    assert rec.status is gate.R11bGateStatus.VERIFIED
    assert rec.passed is True
    assert rec.max_real_eig <= -2.0 + 1e-12
    f0 = (50.0 / (2 * math.pi), 100.0 / (2 * math.pi))
    fd = (math.sqrt(2496.0) / (2 * math.pi), math.sqrt(9975.0) / (2 * math.pi))
    assert rec.undamped_f_hz == pytest.approx(f0)
    assert rec.damped_f_hz == pytest.approx(fd)
    assert len(rec.receipt_sha256) == 64 and "-0.0" not in rec.to_canonical_json()


def test_tv02_skipped_host_vs_missing_payload_fail_closed() -> None:
    mj = _chain("mujoco")
    skip = ev(None, mj, host_r2025b_available=False)
    assert skip.status is gate.R11bGateStatus.SKIPPED_HOST_UNAVAILABLE
    assert skip.passed is False
    with pytest.raises(gate.R11bContractError):
        ev(None, mj, host_r2025b_available=True)


def test_tv03_rigid_shaft_and_wrong_release_fail_closed() -> None:
    over = {"native_body_name": "Rigid Shaft", "reconciled_r6_revolute_chain": False}
    with pytest.raises(gate.R11bTopologyConflictError):
        _chain("simscape", **over)
    with pytest.raises(gate.R11bContractError, match="R2025b"):
        bad_rel = _chain("simscape", matlab_release="R2026a")
        ev(bad_rel, _chain("mujoco"), host_r2025b_available=True)


def test_tv04_failed_parity_and_anti_loosening_lock() -> None:
    mj = _chain("mujoco")
    bad_k = _chain("simscape", stiffness_matrix=np.diag([104.0, 100.0]))
    bad = dataclasses.replace(bad_k, tip_deflection_m=0.045)
    rec = ev(bad, mj, host_r2025b_available=True)
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY and not rec.passed
    gate.verify_r11b_chain_receipt(rec)
    with pytest.raises(gate.R11bContractError):
        ev(bad, mj, host_r2025b_available=True, strict=True)
    with pytest.raises(gate.R11bToleranceLooseningError):
        gate.R11bParityTolerancesV1(max_tip_deflection_err_m=2.5e-3)


def test_tv05_negative_damping_or_non_spd_mass_triggers_spectral_error() -> None:
    with pytest.raises(gate.R11bSpectralInstabilityError):
        _chain("simscape", damping_matrix=np.diag([-0.05, 0.1]))
    with pytest.raises(gate.R11bSpectralInstabilityError):
        _chain("simscape", mass_matrix=np.diag([0.04, -0.01]))


@pytest.mark.parametrize("bad_scalar", _BAD)
def test_tv06_bool_nan_inf_int53_overflow_rejected(bad_scalar: object) -> None:
    with pytest.raises(gate.R11bNumericHygieneError):
        _chain("simscape", tip_deflection_m=bad_scalar)  # type: ignore[arg-type]


def test_tv07_ragged_object_and_cyclic_deep_inputs_rejected() -> None:
    with pytest.raises(gate.R11bNumericHygieneError):
        gate.R11bChainSpecV1.validate_matrix([[1.0, 0.0], [1.0]], field="mass_matrix")
    with pytest.raises(gate.R11bNumericHygieneError):
        gate.R11bChainSpecV1.validate_matrix(np.eye(2, dtype=object), field="M")
    cyc: list[object] = []
    cyc.append(cyc)
    with pytest.raises(gate.R11bNestingDepthError):
        gate.R11bChainSpecV1.validate_metadata({"cycle": cyc})
    deep: object = 1.0
    for _ in range(18):
        deep = [deep]
    with pytest.raises(gate.R11bNestingDepthError):
        gate.R11bChainSpecV1.validate_metadata(deep)


def test_tv08_python_o_ast_no_bare_assert_or_print() -> None:
    tree = ast.parse(inspect.getsource(gate))
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    fns = {getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not asserts and "print" not in fns


def test_tv09_verifier_recomputes_verdict_and_rejects_forged_receipt() -> None:
    sim = _chain("simscape", tip_deflection_m=0.0432)
    rec = ev(sim, _chain("mujoco"), host_r2025b_available=True)
    tampered = dataclasses.replace(rec, receipt_sha256="0" * 64)
    with pytest.raises(gate.R11bContractError):
        gate.verify_r11b_chain_receipt(tampered)
    forged = dataclasses.replace(rec, status=gate.R11bGateStatus.FAILED_PARITY)
    object.__setattr__(forged, "receipt_sha256", gate.seal_r11b_receipt_sha256(forged))
    with pytest.raises(gate.R11bContractError):
        gate.verify_r11b_chain_receipt(forged)


def test_tv10_resealed_rewritten_receipt_rejected_against_the_chains() -> None:
    mj = _chain("mujoco")
    bad = dataclasses.replace(
        _chain("simscape", stiffness_matrix=np.diag([104.0, 100.0])),
        tip_deflection_m=0.045,
    )
    rec = ev(bad, mj, host_r2025b_available=True)
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY
    assert len(rec.violations) == 4 and rec.passed is False
    forged = dataclasses.replace(
        rec,
        status=gate.R11bGateStatus.VERIFIED,
        passed=True,
        tip_deflection_err_m=0.0,
        freq_rel_err_max=0.0,
        param_abs_err=0.0,
        violations=(),
    )
    forged = dataclasses.replace(
        forged, receipt_sha256=gate.seal_r11b_receipt_sha256(forged)
    )
    with pytest.raises(gate.R11bContractError, match="recompute"):
        gate.verify_r11b_chain_receipt(forged, simscape_chain=bad, mujoco_ref=mj)
    other = _chain("simscape", tip_deflection_m=0.0432)
    with pytest.raises(gate.R11bContractError, match="evidence digest"):
        gate.verify_r11b_chain_receipt(rec, simscape_chain=other, mujoco_ref=mj)


@pytest.mark.parametrize(
    "native_name",
    [
        "Rigid Shaft",
        "Rigid Shaft ",
        " Rigid Shaft",
        "rigid shaft",
        "RIGID SHAFT",
        "Rigid  Shaft",
        "RigidShaft",
        "Rigid Shaft_1",
        "RigidShaft1",
        "RigidShaft12",
        "GolfSwing3D_Kinetic/Club/Rigid Shaft",
        "GolfSwing3D_Kinetic/Club/Rigid Shaft/Rigid Shaft",
        "solid_reference:GolfSwing3D_Kinetic/Club/Clubface Vector/Rigid Shaft",
        "GolfSwing3D_Kinetic/Club/Rigid Shaft/",
    ],
)
def test_tv11_every_rigid_shaft_name_variant_fails_closed(native_name: str) -> None:
    over = {"native_body_name": native_name, "reconciled_r6_revolute_chain": False}
    with pytest.raises(gate.R11bTopologyConflictError):
        _chain("simscape", **over)
    assert _chain("simscape", **dict(over, reconciled_r6_revolute_chain=True))


def test_tv12_topology_refusal_is_scoped_to_the_simscape_export() -> None:
    mj = _chain(
        "mujoco", native_body_name="Rigid Shaft", reconciled_r6_revolute_chain=False
    )
    assert ev(None, mj, host_r2025b_available=False).status is (
        gate.R11bGateStatus.SKIPPED_HOST_UNAVAILABLE
    )


def test_tv13_tip_floor_alone_breaches_parity() -> None:
    rec = ev(
        _chain("simscape", tip_deflection_m=0.0445),
        _chain("mujoco"),
        host_r2025b_available=True,
    )
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY and not rec.passed
    assert [v.split("=")[0] for v in rec.violations] == ["tip_deflection_err"]


def test_tv14_parameter_identity_floor_alone_breaches_parity() -> None:
    sim = _chain("simscape", mass_matrix=np.diag([0.04 + 1e-9, 0.01]))
    rec = ev(sim, _chain("mujoco"), host_r2025b_available=True)
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY and not rec.passed
    assert [v.split("=")[0] for v in rec.violations] == ["param_identity_err"]


def test_tv15_frequency_floor_breaches_parity_at_4_percent_stiffness() -> None:
    sim = _chain("simscape", stiffness_matrix=np.diag([104.0, 104.0]))
    rec = ev(sim, _chain("mujoco"), host_r2025b_available=True)
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY and not rec.passed
    assert [v.split("=")[0] for v in rec.violations] == [
        "undamped_mode_1_rel_err",
        "undamped_mode_2_rel_err",
        "damped_mode_1_rel_err",
        "damped_mode_2_rel_err",
        "param_identity_err",
    ]


@pytest.mark.parametrize(
    ("exported", "rewrite"),
    [
        (True, {"max_real_eig": -99.0}),
        (False, {"max_real_eig": -99.0}),
        (False, {"undamped_f_hz": (1.0, 2.0)}),
        (False, {"damped_f_hz": (1.0, 2.0)}),
        (False, {"freq_rel_err_max": 0.0}),
    ],
)
def test_tv16_resealed_spectrum_rewrite_rejected_against_the_chains(
    exported: bool, rewrite: dict[str, object]
) -> None:
    mj = _chain("mujoco")
    sim = _chain("simscape") if exported else None
    rec = ev(sim, mj, host_r2025b_available=exported)
    gate.verify_r11b_chain_receipt(rec, simscape_chain=sim, mujoco_ref=mj)
    forged = dataclasses.replace(rec, **rewrite)  # type: ignore[arg-type]
    seal = gate.seal_r11b_receipt_sha256(forged)
    forged = dataclasses.replace(forged, receipt_sha256=seal)
    with pytest.raises(gate.R11bContractError, match="recompute"):
        gate.verify_r11b_chain_receipt(forged, simscape_chain=sim, mujoco_ref=mj)


def test_tv17_frequency_floor_alone_breaches_parity() -> None:
    # Near critical damping a sub-1e-12 damping delta moves damped mode 1 by >20 %.
    sim = _chain("simscape", damping_matrix=np.diag([4.0 - 1.2e-12, 0.1]))
    mj = _chain("mujoco", damping_matrix=np.diag([4.0 - 2.0e-12, 0.1]))
    rec = ev(sim, mj, host_r2025b_available=True)
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY and not rec.passed
    assert [v.split("=")[0] for v in rec.violations] == ["damped_mode_1_rel_err"]


_HEAVY_I3 = ((0.9, 0.0, 0.0), (0.0, 0.9, 0.0), (0.0, 0.0, 0.9))


def test_tv18_segment_inertia_mismatch_breaches_parity_and_is_digest_bound() -> None:
    mj = _chain("mujoco")
    sim = _chain("simscape", segment_inertias_kgm2=(_HEAVY_I3, _HEAVY_I3))
    rec = ev(sim, mj, host_r2025b_available=True)
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY and not rec.passed
    assert [v.split("=")[0] for v in rec.violations] == ["param_identity_err"]
    assert rec.param_abs_err == pytest.approx(0.9 - 1e-4)
    assert gate.evidence_r11b_chain_sha256(sim, mj) != gate.evidence_r11b_chain_sha256(
        _chain("simscape"), mj
    )
    gate.verify_r11b_chain_receipt(rec, simscape_chain=sim, mujoco_ref=mj)


def test_tv19_joint_axis_mismatch_breaches_parity_at_the_1e_9_floor() -> None:
    mj = _chain("mujoco")
    jittered = _chain("simscape", joint_axes=((0.0, 1.0, 1e-10), (0.0, 1.0, 0.0)))
    assert ev(jittered, mj, host_r2025b_available=True).status is (
        gate.R11bGateStatus.VERIFIED
    )
    nudged = _chain("simscape", joint_axes=((0.0, 1.0, 1e-8), (0.0, 1.0, 0.0)))
    nudge = ev(nudged, mj, host_r2025b_available=True)
    assert nudge.status is gate.R11bGateStatus.FAILED_PARITY and not nudge.passed
    assert [v.split("=")[0] for v in nudge.violations] == ["joint_axis_err"]
    rotated = _chain("simscape", joint_axes=((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    rec = ev(rotated, mj, host_r2025b_available=True)
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY and not rec.passed
    assert [v.split("=")[0] for v in rec.violations] == ["joint_axis_err"]
    assert gate.evidence_r11b_chain_sha256(rotated, mj) != (
        gate.evidence_r11b_chain_sha256(_chain("simscape"), mj)
    )
    gate.verify_r11b_chain_receipt(rec, simscape_chain=rotated, mujoco_ref=mj)


@pytest.mark.parametrize(
    "payload",
    [
        [["0.04", "0"], ["0", "0.01"]],
        [["x", 0.0], [0.0, 1.0]],
        [[1.0, False], [False, True]],
        [[1.0, 0.0], [0.0, True]],
        [[1.0, 0.0], [0.0, np.bool_(True)]],
    ],
)
def test_tv20_matrix_hygiene_rejects_string_and_bool_leaves(
    payload: object,
) -> None:
    with pytest.raises(gate.R11bNumericHygieneError):
        gate.R11bChainSpecV1.validate_matrix(payload, field="mass_matrix")
    with pytest.raises(gate.R11bNumericHygieneError):
        _chain("simscape", stiffness_matrix=payload)  # type: ignore[arg-type]
    assert gate.R11bChainSpecV1.validate_matrix(
        [[0.04, 0.0], [0.0, 0.01]], field="mass_matrix"
    )[0, 0] == pytest.approx(0.04)


def test_tv21_tip_floor_default_is_pinned_at_two_mm() -> None:
    field = gate.R11bParityTolerancesV1.__dataclass_fields__["max_tip_deflection_err_m"]
    assert field.default == 2.0e-3
    assert gate.R11bParityTolerancesV1().max_tip_deflection_err_m == 2.0e-3


def test_tv22_tip_err_just_above_two_mm_floor_fails_alone() -> None:
    rec = ev(
        _chain("simscape", tip_deflection_m=0.042 + 2.1e-3),
        _chain("mujoco"),
        host_r2025b_available=True,
    )
    assert rec.status is gate.R11bGateStatus.FAILED_PARITY and not rec.passed
    assert [v.split("=")[0] for v in rec.violations] == ["tip_deflection_err"]
    assert rec.tip_deflection_err_m == pytest.approx(2.1e-3)


def test_tv23_tip_err_just_below_two_mm_floor_passes() -> None:
    rec = ev(
        _chain("simscape", tip_deflection_m=0.042 + 1.9e-3),
        _chain("mujoco"),
        host_r2025b_available=True,
    )
    assert rec.status is gate.R11bGateStatus.VERIFIED and rec.passed
    assert rec.violations == ()
    assert rec.tip_deflection_err_m == pytest.approx(1.9e-3)
