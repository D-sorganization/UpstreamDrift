"""TDD unit tests for exact-mass .osim builder and ID parity gate (#15793 A3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import defusedxml.ElementTree as SafeET
import numpy as np
import pytest

from src.config.parity_tolerances_loader import (
    ParityToleranceError,
    registered_maximum,
)
from src.engines.physics_engines.opensim.python.motion_matching import (
    exact_mass_id_parity as emp,
)
from src.engines.physics_engines.opensim.python.motion_matching import (
    skeleton_dimension_audit as sda,
)

pytestmark = [pytest.mark.unit]
_ROOT = Path(__file__).resolve().parents[4]
_SCALED = _ROOT / "src/engines/physics_engines/opensim/models/golf_humanoid_scaled.osim"


def _specs() -> tuple[emp.BodyInertialSpec, ...]:
    """Return a valid two-body inertial specification chain."""
    p_in = (0.114711, 0.114711, 0.0711124, 0.002, -0.001, 0.0015)
    t_in = (1.9312124, 1.0905071, 1.9312124, 0.0, 0.0, 0.0)
    p = emp.BodyInertialSpec("pelvis", 12.4088157, (-0.08, 0.0, 0.0), p_in)
    t = emp.BodyInertialSpec("torso", 28.2658007, (-0.03, 0.35, 0.0), t_in, "pelvis")
    return (p, t)


def test_body_inertial_spec_rejects_invalid_mass_and_inertia() -> None:
    """BodyInertialSpec rejects bad mass, non-symmetric, non-PD, and triangle."""
    for bad in (0.0, -2.5, float("nan")):
        with pytest.raises(ValueError):
            emp.BodyInertialSpec("p", bad, (0, 0, 0), (0.1, 0.1, 0.1, 0, 0, 0))
    non_sym = np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError):
        emp.BodyInertialSpec("p", 5.0, (0, 0, 0), non_sym)
    bad_i: tuple[Any, ...] = (
        (0.0, 1.0, 1.0, 0.0, 0.0, 0.0),
        (-0.1, 1.0, 1.0, 0.0, 0.0, 0.0),
        (0.1, 0.1, 0.1, 0.2, 0.0, 0.0),
        (1.0, 1.0, 2.0, 0.0, 0.0, 0.0),
        (1.0, 1.0, 2.5, 0.0, 0.0, 0.0),
        (3.0, 1.0, 1.5, 0.0, 0.0, 0.0),
    )
    for t in bad_i:
        with pytest.raises(ValueError):
            emp.BodyInertialSpec("p", 5.0, (0, 0, 0), t)


def test_generate_exact_mass_osim_xml_roundtrip(tmp_path: Path) -> None:
    """Generated .osim parses cleanly via defusedxml and audits with 0.0 delta."""
    specs, out = _specs(), tmp_path / "canonical_v2_exact.osim"
    res = emp.generate_exact_mass_osim_xml(specs, model_name="cv2", output_path=out)
    assert res.body_count == 2
    assert res.total_mass_kg == pytest.approx(sum(s.mass_kg for s in specs), abs=0.0)
    model = SafeET.fromstring(res.xml_text).find("Model")
    assert model is not None and model.attrib["name"] == "cv2"
    parsed = {b.attrib["name"]: b for b in model.findall("./BodySet/objects/Body")}
    for s in specs:
        el = parsed[s.name]
        assert float(el.findtext("mass") or 0.0) == s.mass_kg
        com = tuple(float(v) for v in (el.findtext("mass_center") or "").split())
        inert = tuple(float(v) for v in (el.findtext("inertia") or "").split())
        assert com == s.mass_center_m and inert == s.inertia_kg_m2

    refs = {s.name: s.mass_kg for s in specs}
    audit = sda.audit_osim_skeleton_dimensions(
        out, reference_masses=refs, mass_tolerance_kg=0.0
    )
    assert audit.passed and not audit.mass_mismatches and not audit.violations
    assert all(audit.body_map[s.name].mass_delta_kg == 0.0 for s in specs)

    p_out = tmp_path / "patched.osim"
    p_res = emp.generate_exact_mass_osim_xml(
        specs, template_osim_path=_SCALED, output_path=p_out
    )
    p_aud = sda.audit_osim_skeleton_dimensions(
        p_out, reference_masses=refs, mass_tolerance_kg=0.0
    )
    assert p_res.body_count == 23 and p_aud.passed
    assert p_aud.body_map["pelvis"].mass_delta_kg == 0.0


def test_evaluate_inverse_dynamics_parity_passes_within_tolerance() -> None:
    """Parity gate passes when gravity and ID torques satisfy relative L2 <= 1e-3."""
    mj_g = np.array([[10.0, -20.0, 5.0], [0.0, 0.0, 0.0]])
    os_g = np.array([[10.005, -20.0, 5.0], [3e-6, -3e-6, 0.0]])
    mj_i = np.array([[40.0, -15.0, 8.0], [0.002, 0.0, 0.0]])
    os_i = np.array([[40.01, -15.0, 8.0], [0.002 + 5e-6, 0.0, 0.0]])
    rep = emp.evaluate_inverse_dynamics_parity(mj_g, os_g, mj_i, os_i)
    assert rep.passed and not rep.violations
    assert rep.relative_l2_tol == pytest.approx(1e-3, abs=0.0)
    assert rep.floor_nm == pytest.approx(0.01, abs=0.0)
    assert rep.gravity_relative_l2 <= 1e-3 and rep.id_torque_relative_l2 <= 1e-3


@pytest.mark.parametrize(
    ("g_err", "id_err", "expected"),
    [
        (0.05, 0.0, ("gravity_load_parity_exceeded",)),
        (0.0, 0.05, ("inverse_dynamics_torque_parity_exceeded",)),
        (
            0.05,
            0.05,
            (
                "gravity_load_parity_exceeded",
                "inverse_dynamics_torque_parity_exceeded",
            ),
        ),
    ],
)
def test_evaluate_inverse_dynamics_parity_flags_named_violations(
    g_err: float, id_err: float, expected: tuple[str, ...]
) -> None:
    """Parity gate fails closed with named violations for gravity/ID drift."""
    mj_g, mj_i = np.array([[10.0, 0.0, 0.0]]), np.array([[20.0, 0.0, 0.0]])
    os_g, os_i = mj_g.copy(), mj_i.copy()
    os_g[0, 0] += g_err
    os_i[0, 0] += id_err
    rep = emp.evaluate_inverse_dynamics_parity(mj_g, os_g, mj_i, os_i)
    assert not rep.passed and set(expected).issubset(rep.violations)


def test_evaluate_inverse_dynamics_parity_floor_and_bad_inputs_fail_closed() -> None:
    """Near-zero torques respect 0.01 N*m floor; bad inputs fail closed."""
    z = np.zeros((3, 2))
    bad_f = emp.evaluate_inverse_dynamics_parity(z, np.full((3, 2), 2e-5), z, z)
    assert not bad_f.passed and "gravity_load_parity_exceeded" in bad_f.violations
    bad_n = emp.evaluate_inverse_dynamics_parity(z, np.full((3, 2), np.nan), z, z)
    assert not bad_n.passed and "non_finite_values:gravity" in bad_n.violations
    bad_s = emp.evaluate_inverse_dynamics_parity(z, np.zeros((2, 2)), z, z)
    assert not bad_s.passed and "shape_mismatch:gravity" in bad_s.violations


def test_a3_defaults_equal_the_registered_budgets() -> None:
    """The gate's shipped defaults are the #15794 record, not a second copy."""
    assert (
        registered_maximum("instantaneous_dynamics", "relative_l2")
        == emp.DEFAULT_RELATIVE_L2_TOL
    )
    assert (
        registered_maximum("instantaneous_dynamics", "torque_floor_nm")
        == emp.DEFAULT_TORQUE_FLOOR_NM
    )


def test_registered_budget_cannot_be_loosened_at_the_call_site() -> None:
    """#15794: neither recorded budget may be widened into a manufactured pass."""
    mj = np.array([[10.0, 0.0, 0.0]])
    os = mj + 0.05
    assert not emp.evaluate_inverse_dynamics_parity(mj, os, mj, os).passed
    with pytest.raises(ParityToleranceError, match="relative_l2"):
        emp.evaluate_inverse_dynamics_parity(mj, os, mj, os, relative_l2_tol=1.0)
    with pytest.raises(ParityToleranceError, match="torque_floor_nm"):
        emp.evaluate_inverse_dynamics_parity(mj, os, mj, os, floor_nm=1.0e6)


def test_tighter_thresholds_stay_caller_supplied() -> None:
    """A stricter threshold than the record stays legal and still fails closed."""
    mj = np.array([[10.0, 0.0, 0.0]])
    os = mj + 0.05
    rep = emp.evaluate_inverse_dynamics_parity(
        mj, os, mj, os, relative_l2_tol=1e-4, floor_nm=1e-4
    )
    assert not rep.passed and rep.relative_l2_tol == 1e-4
