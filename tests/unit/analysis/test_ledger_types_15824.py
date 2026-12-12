"""TDD unit tests for WP-0 shared ledger types and v2 schema (#15824)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest

from src.shared.python.analysis import ledger_types as lt
from src.shared.python.simulation_backends import ztcf_zvcf, zvcf_v2

pytestmark = [pytest.mark.unit, pytest.mark.scientific]
_SCHEMA = Path(__file__).parents[3] / "schemas/counterfactual_bundle_v2.schema.json"


def _oracle() -> tuple[np.ndarray, dict[str, Any], lt.PowerBalanceLedger]:
    q, qd = np.array([0.5, -0.3]), np.array([4.0, -2.5])
    u, B = np.array([18.0, -3.2]), np.array([[1.0, 0.25], [0.0, 1.0]])
    Q_ext, J, lam = np.array([0.0, -0.35]), np.array([[0.0, 1.0]]), np.array([2.4])
    c2, s2 = float(np.cos(q[1])), float(np.sin(q[1]))
    M = np.array([[0.644 + 0.24 * c2, 0.14 + 0.12 * c2], [0.14 + 0.12 * c2, 0.14]])
    c_v = np.array(
        [-0.12 * s2 * (2 * qd[0] * qd[1] + qd[1] ** 2), 0.12 * s2 * qd[0] ** 2]
    )
    g2 = 0.2 * 9.80665 * np.cos(q[0] + q[1])
    g_v = np.array([1.14 * 9.80665 * np.cos(q[0]) + g2, g2])
    Kx, Dx = np.array([0.0, 120.0 * q[1] + 4.5]), np.array([0.0, 1.8 * qd[1]])
    loads = (B @ u, -c_v, -g_v, -Kx, -Dx, J.T @ lam, Q_ext)
    t: dict[str, Any] = dict(
        zip(lt.LEDGER_ACCEL_KEYS, (np.linalg.solve(M, v) for v in loads), strict=True)
    )
    t["a_full"] = np.sum(list(t.values()), axis=0)
    t["a_drift"] = t["a_full"] - t["a_act"]
    t["a_zvcf_v2"], t["a_ztcf_v1"] = t["a_act"], t["a_drift"]
    t["a_zvbl_v1"] = t["a_gravity"] + t["a_shaft_elastic"]
    pwrs = (float(v @ qd) for v in (-Kx, -Dx, B @ u, -g_v, J.T @ lam, Q_ext))
    return M, t, lt.PowerBalanceLedger(*pwrs)


def test_keys_enums_and_reexports() -> None:
    keys = lt.LEDGER_ACCEL_KEYS
    assert len(keys) == 7 and keys[0] == "a_act" and keys[3] == "a_shaft_elastic"
    assert keys[1:5] + (keys[6],) == lt.DRIFT_LEDGER_KEYS
    assert keys == ztcf_zvcf.LEDGER_ACCEL_KEYS
    assert ztcf_zvcf.ContactConvention is lt.ContactConvention
    assert ztcf_zvcf.HandWrenchFrame is lt.HandWrenchFrame
    assert ztcf_zvcf.WrenchConvention is lt.WrenchConvention
    assert [c.value for c in lt.ContactConvention] == [
        "frozen_reaction",
        "resolved_contact",
    ]
    frames = [f.value for f in lt.HandWrenchFrame]
    assert frames == ["world_z_up", "grip_local", "club_hosel_local"]


def test_spd_power_ledger_and_contracts() -> None:
    M, terms, pwr = _oracle()
    M_ok = lt.validate_spd_mass_matrix(M)
    assert M_ok.dtype == np.float64 and not M_ok.flags.writeable
    for bad_m in ([[1.0, 2.0], [2.0, 1.0]], np.diag([1.0, 1e-13])):
        with pytest.raises(zvcf_v2.ZvcfNonSPDError):
            lt.validate_spd_mass_matrix(bad_m)
    with pytest.raises(zvcf_v2.ZvcfNonFiniteInputError):
        lt.validate_spd_mass_matrix([[True, 0.0], [0.0, 1.0]])
    assert np.isclose(pwr.power_elastic_w, -78.75, atol=1e-12)
    assert np.isclose(pwr.power_damping_w, -11.25, atol=1e-12)
    pwr.validate_elastic_rate(78.75)
    with pytest.raises(zvcf_v2.ZvcfContractError):
        lt.PowerBalanceLedger(0.0, 1e-3, 0.0, 0.0, 0.0)
    cc = lt.ContactConvention.FROZEN_REACTION
    led = lt.CoupledAccelerationLedger(0.1, power=pwr, contact_convention=cc, **terms)
    assert led.normalized_closure_residual < 1e-10 and not led.a_full.flags.writeable
    assert led.wrench_convention is lt.WrenchConvention.FORCE_ON_CLUB_BY_HANDS
    for k in ("a_full", "a_zvcf_v2"):
        bad = {**terms, k: terms[k] + np.array([1e-3, 0.0])}
        with pytest.raises(zvcf_v2.ZvcfContractError):
            lt.CoupledAccelerationLedger(0.1, power=pwr, contact_convention=cc, **bad)


def test_counterfactual_bundle_v2_schema() -> None:
    schema = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    val = jsonschema.Draft202012Validator(schema)
    _, terms, pwr = _oracle()
    cc = lt.ContactConvention.FROZEN_REACTION
    led_d = lt.CoupledAccelerationLedger(
        0.1, power=pwr, contact_convention=cc, **terms
    ).to_schema_dict()
    m_req = schema["$defs"]["playerMetrics"]["required"]
    r_req = schema["properties"]["rollouts"]["required"]
    roll = {
        "time_s": [0.0],
        "q": [[0.5, -0.3]],
        "qdot": [[4.0, -2.5]],
        "u": [[18.0, -3.2]],
        "hand_wrench_6d": [[0.0] * 6],
        "player_metrics": dict.fromkeys(m_req, 1.0),
    }
    bundle: dict[str, Any] = {
        "schema_version": lt.COUNTERFACTUAL_BUNDLE_SCHEMA_VERSION,
        "coordinate_frame": "z_up_rh",
        "units": "SI_float64",
        "contact_convention": "frozen_reaction",
        "hand_wrench_frame": "grip_local",
        "wrench_convention": "force_on_club_by_hands",
        "fixed_state_ledger": led_d,
        "rollouts": dict.fromkeys(r_req, roll),
    }
    val.validate(bundle)
    bad_led = {**led_d, "normalized_closure_residual": 1e-8}
    for bad in ({**bundle, "extra": 1}, {**bundle, "fixed_state_ledger": bad_led}):
        with pytest.raises(jsonschema.ValidationError):
            val.validate(bad)
