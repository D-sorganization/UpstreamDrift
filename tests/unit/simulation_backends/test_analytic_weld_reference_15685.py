"""Closed-form reference for the ZTCF/ZVCF hand-on-club split (#15685).

A club with a tilted inertia is welded to a hub that turns about the world
``y`` axis. The reference values are Newton-Euler for a rigid body turning
about a fixed axis; they never touch the KKT solver, the closure Jacobian or
``Jdot v``. A solver and a recorded fixture can share one error; this cannot.

The mutation tests show the trap: a flipped closure drift, a dropped
gyroscopic term and grip-frame rows read as world-frame rows each keep ``drift + control =
total`` to rounding and are caught only by the closed form.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.simulation_backends.analytic_weld_reference import (
    TiltedClubOnHub,
)
from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
    constrained_acceleration_at,
    drift_and_control_states,
)
from src.shared.python.simulation_backends.hand_force_split import (
    hand_force_split,
    hand_wrench_split,
)
from src.shared.python.simulation_backends.protocol import (
    ConstrainedEquationsOfMotionProvider,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

RTOL = 1e-11


def _assert_close(
    actual, expected, rtol: float = RTOL, scale: float | None = None
) -> None:
    """Relative check scaled by the expected norm (never a bare absolute)."""
    actual_arr = np.asarray(actual, dtype=np.float64)
    expected_arr = np.asarray(expected, dtype=np.float64)
    if scale is None:
        scale = max(
            float(np.linalg.norm(expected_arr)), float(np.linalg.norm(actual_arr))
        )
    tol = rtol * scale if scale > 0 else rtol * 1e-300
    diff = float(np.max(np.abs(actual_arr - expected_arr))) if actual_arr.size else 0.0
    assert diff <= tol, f"diff {diff} > {tol} (scale {scale})"


#: hub angle [rad], hub rate [rad/s], hub torque [N m]
STATES = ((0.0, 0.0, 0.0), (0.7, 0.0, 4.0), (0.7, -6.0, 0.0), (-1.9, 11.0, -3.5))
states = pytest.mark.parametrize(("theta", "omega", "torque"), STATES)


@pytest.fixture(scope="module")
def case() -> TiltedClubOnHub:
    return TiltedClubOnHub()


def _split(case, theta, omega, torque, frame_at=None):
    q, v = case.state(theta, omega)
    return hand_wrench_split(
        case,
        frame_at or case.frame_at,
        case.club_load,
        lambda _q: np.zeros(3),
        q,
        v,
        case.load(torque),
    )


def test_case_is_a_constrained_provider_on_its_closure(case) -> None:
    assert isinstance(case, ConstrainedEquationsOfMotionProvider)
    q, v = case.state(0.7, -6.0)
    _assert_close(
        case.closure_jacobian(q) @ v,
        0.0,
        rtol=1e-13,
        scale=float(np.linalg.norm(case.closure_jacobian(q)))
        * float(np.linalg.norm(v)),
    )
    # The tilt makes the gyroscopic moment and the off-axis weld moment real.
    assert np.linalg.norm(case.bias_forces(q, v)[4:]) > 1.0


@states
def test_hub_acceleration_is_the_compound_pendulum(case, theta, omega, torque) -> None:
    """Angular momentum about the hub axis: ``I_yy alpha = tau + gravity moment``."""
    q, v = case.state(theta, omega)
    (a_drift, _), (a_control, _) = drift_and_control_states(
        case, q, v, case.load(torque)
    )
    ref = case.reference(theta, omega, torque)
    _assert_close(a_drift[0], ref.drift.alpha)
    _assert_close(a_control[0], ref.control.alpha)


@states
def test_hand_on_club_parts_match_newton_euler(case, theta, omega, torque) -> None:
    """Force and free torque at the grip, world frame, on the club (``-lambda``)."""
    split = _split(case, theta, omega, torque)
    ref = case.reference(theta, omega, torque)
    for part, expected in (("ztcf", ref.drift), ("zvcf", ref.control)):
        trail = split.part("trail", part)
        _assert_close(trail.force_n[0], expected.force_n)
        _assert_close(trail.torque_nm[0], expected.torque_nm)
        _assert_close(trail.point_m[0], ref.grip_point_m, rtol=1e-14)
        # One weld carries the club: nothing is left for a second hand.
        lead = split.part("lead", part)
        scale = max(
            float(np.linalg.norm(expected.force_n)),
            float(np.linalg.norm(expected.torque_nm)),
        )
        _assert_close(lead.force_n[0], 0.0, scale=scale)
        _assert_close(lead.torque_nm[0], 0.0, scale=scale)


def test_drift_is_centripetal_weight_and_gyroscopic(case) -> None:
    """Signs a picture shows: the hand pulls the club inward and holds it up."""
    theta, omega = 0.0, 9.0
    ref = case.reference(theta, omega, 0.0)
    q, v = case.state(theta, omega)
    force = hand_force_split(case, case.frame_at, q, v, case.load(0.0)).drift_n[0]
    _assert_close(force, ref.drift.force_n)
    radial = case.com_m(theta) * np.array([1.0, 0.0, 1.0])
    assert force @ radial < -0.5 * case.club_mass_kg * omega**2 * (radial @ radial)
    still = case.reference(np.pi / 2, 0.0, 0.0)  # club hangs straight down
    _assert_close(
        still.drift.force_n,
        [0.0, 0.0, case.club_mass_kg * case.gravity_m_s2],
        rtol=1e-14,
    )
    # The off-axis weld moment grows with the square of the rate.
    slow, fast = (case.reference(0.3, w, 0.0).drift.torque_nm[[0, 2]] for w in (0, 9))
    assert np.linalg.norm(fast - slow) > 1.0


def test_control_has_no_velocity_or_gravity(case) -> None:
    fast, still = (case.reference(0.7, w, 4.0).control for w in (-6.0, 0.0))
    np.testing.assert_array_equal(fast.force_n, still.force_n)
    doubled = case.reference(0.7, 0.0, 8.0).control
    _assert_close(doubled.force_n, 2 * still.force_n, rtol=1e-14)


class _FlippedDrift(TiltedClubOnHub):
    def closure_drift(self, q, v):
        return -super().closure_drift(q, v)


class _NoGyroscopicTerm(TiltedClubOnHub):
    def bias_forces(self, q, v):
        return super().bias_forces(q, np.zeros_like(v))


def _read_rows_as_world(q):
    """A consumer that takes the grip-frame rows for world-frame rows."""
    return np.eye(3), TiltedClubOnHub().frame_at(q)[1]


@pytest.mark.parametrize(
    ("mutant", "frame_at"),
    [
        (_FlippedDrift, None),
        (_NoGyroscopicTerm, None),
        (TiltedClubOnHub, _read_rows_as_world),
    ],
    ids=["flipped_drift", "no_gyroscopic_term", "rows_read_as_world"],
)
def test_self_consistency_misses_what_the_closed_form_catches(mutant, frame_at) -> None:
    """Each wrong model still sums exactly; only the reference sees the error."""
    wrong = mutant()
    theta, omega, torque = 0.7, -6.0, 4.0
    q, v = wrong.state(theta, omega)
    (_, lam_d), (_, lam_c) = drift_and_control_states(wrong, q, v, wrong.load(torque))
    _, lam = constrained_acceleration_at(wrong, q, v, wrong.load(torque))
    _assert_close(lam_d + lam_c, lam)

    split = _split(wrong, theta, omega, torque, frame_at)
    ref = TiltedClubOnHub().reference(theta, omega, torque)
    got = split.total("trail")
    miss = max(
        np.max(np.abs(got.force_n[0] - ref.drift.force_n - ref.control.force_n)),
        np.max(np.abs(got.torque_nm[0] - ref.drift.torque_nm - ref.control.torque_nm)),
    )
    assert miss > 0.1


def test_contracts(case) -> None:
    with pytest.raises(ValueError, match="positive"):
        TiltedClubOnHub(club_mass_kg=0.0)
    with pytest.raises(ValueError, match="symmetric positive definite"):
        TiltedClubOnHub(club_inertia_kg_m2=np.diag([1.0, -1.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        case.state(np.nan, 0.0)
    with pytest.raises(ValueError, match="length 7"):
        case.mass_matrix(np.zeros(3))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hub_inertia_kg_m2": True},
        {"hub_inertia_kg_m2": np.nan},
        {"hub_inertia_kg_m2": np.inf},
        {"hub_inertia_kg_m2": -1.0},
        {"hub_inertia_kg_m2": "0.35"},
        {"hub_inertia_kg_m2": None},
        {"club_mass_kg": False},
        {"club_mass_kg": np.inf},
        {"gravity_m_s2": 0.0},
        {"gravity_m_s2": -9.81},
        {"gravity_m_s2": True},
        {"club_inertia_kg_m2": np.diag([1.0, 1.0, np.nan])},
        {"club_inertia_kg_m2": np.eye(2)},
        {"club_inertia_kg_m2": np.full((3, 3), True)},
        {"club_inertia_kg_m2": [[1, 0, 0], [0, 1, 0], [0, 0, "1"]]},
        {"grip_m": [0.1, 0.2]},
        {"grip_m": [0.1, np.inf, 0.0]},
        {"grip_m": np.array([True, False, True])},
        {"com_offset_m": [0.1, 0.2, 1j]},
        {"tilt_rotvec": "abc"},
        {"grip_frame_rotvec": [0.0, None, 0.0]},
    ],
)
def test_constructor_rejects_invalid_scalars_and_vectors(kwargs) -> None:
    with pytest.raises(ValueError):
        TiltedClubOnHub(**kwargs)


@pytest.mark.parametrize(
    "bad", [True, False, np.nan, np.inf, -np.inf, "1.0", None, [1.0], 1 + 2j]
)
@pytest.mark.parametrize("arg", ["theta", "omega", "torque"])
def test_state_load_reference_reject_invalid_scalars(case, bad, arg) -> None:
    values = {"theta": 0.0, "omega": 0.0, "torque": 0.0}
    values[arg] = bad
    with pytest.raises(ValueError):
        if arg == "torque":
            case.reference(values["theta"], values["omega"], values["torque"])
            case.load(values["torque"])
        else:
            case.state(values["theta"], values["omega"])


@pytest.mark.parametrize(
    "bad_v",
    [
        np.full(7, True),
        np.full(7, np.nan),
        np.full(7, np.inf),
        np.zeros(6),
        np.zeros((7, 1)),
        np.array(["1"] * 7),
        np.array([1 + 1j] * 7),
        [1.0] * 6 + [None],
        "1234567",
        None,
    ],
)
def test_vector_inputs_reject_bool_nan_inf_and_wrong_types(case, bad_v) -> None:
    with pytest.raises(ValueError):
        case.mass_matrix(bad_v)
    with pytest.raises(ValueError):
        case.bias_forces(np.zeros(7), bad_v)


def test_inertia_symmetry_tolerance_is_relative() -> None:
    # A large-magnitude inertia may differ by a relatively tiny asymmetry;
    # a bare absolute atol=1e-12 would reject it, a relative check accepts.
    base = np.diag([1e9, 1e9, 1e9])
    skewed = base.copy()
    skewed[0, 1] = 1e-4  # 1e-13 relative to the 1e9 scale
    TiltedClubOnHub(club_inertia_kg_m2=skewed)
    # But a relatively large asymmetry is still rejected at any scale.
    bad = base.copy()
    bad[0, 1] = 1e3  # 1e-6 relative
    with pytest.raises(ValueError):
        TiltedClubOnHub(club_inertia_kg_m2=bad)
