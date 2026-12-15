"""Exact-model Pinocchio/MuJoCo parity for RNEA and frame Jacobians.

The two engines receive the *same* rigid-body parameters -- joint axes and
parent offsets, masses, centres of mass, and principal inertias -- so a
mismatch cannot hide behind model-construction differences.  The 3R chain is
built once per engine from :data:`LINKS` and compared at deterministic random
states:

* inverse dynamics (RNEA): ``tau = M(q) a + C(q, v) v + g(q)``;
* the tip frame Jacobian, linear and angular, world-aligned.

A deliberately perturbed model proves each comparison discriminates: a 1 %
mass change moves RNEA, and a 1 cm tip shift moves the Jacobian, by orders of
magnitude more than the asserted tolerance.  An independent finite-difference
anchor checks that the Jacobian is the derivative of the tip position.

Tolerance policy: the models are identical, so agreement is asserted at
double-precision solver noise (``rtol=1e-10``, ``atol=1e-12``), not with the
O(10-50 %) bands the legacy composite-geometry comparison needs.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pytest

from src.shared.python.engine_core.engine_availability import (
    MUJOCO_AVAILABLE,
    PINOCCHIO_AVAILABLE,
)

if MUJOCO_AVAILABLE:
    import mujoco

if PINOCCHIO_AVAILABLE:
    import pinocchio

pytestmark = [
    pytest.mark.parity,
    pytest.mark.cross_engine,
    pytest.mark.requires_mujoco,
    pytest.mark.requires_pinocchio,
    pytest.mark.skipif(
        not (PINOCCHIO_AVAILABLE and MUJOCO_AVAILABLE),
        reason="Requires both MuJoCo and Pinocchio",
    ),
    # CI Standard's PR-scoped lane sets UD_REQUIRE_ENGINES=mujoco and installs
    # no Pinocchio wheel, so an undeclared skip errors at setup there.
    pytest.mark.declared_skip(
        issue="#15794",
        reason=(
            "lane installs MuJoCo only; the cross-engine equivalence lane "
            "executes and gates these cases"
        ),
    ),
]

GRAVITY = 9.80665
RTOL = 1e-10
ATOL = 1e-12


@dataclass(frozen=True)
class Link:
    """One revolute link, in the parent joint frame.

    Attributes:
        axis: Unit joint axis in the joint frame.
        origin: Joint origin expressed in the parent joint frame (m).
        com: Centre of mass in the joint frame (m).
        mass: Link mass (kg).
        inertia: Principal moments about the COM in the joint frame (kg m²).
    """

    axis: tuple[float, float, float]
    origin: tuple[float, float, float]
    com: tuple[float, float, float]
    mass: float
    inertia: tuple[float, float, float]

    def __post_init__(self) -> None:
        if self.mass <= 0.0:
            raise ValueError("link mass must be positive")
        if not np.all(np.asarray(self.inertia) > 0.0):
            raise ValueError("principal inertias must be positive")
        if not np.isclose(np.linalg.norm(self.axis), 1.0):
            raise ValueError("joint axis must be a unit vector")


LINKS: tuple[Link, ...] = (
    Link(
        (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.10, 0.0, 0.0), 1.2, (0.012, 0.010, 0.008)
    ),
    Link(
        (0.0, 1.0, 0.0),
        (0.25, 0.0, 0.02),
        (0.12, 0.0, 0.01),
        0.9,
        (0.009, 0.011, 0.007),
    ),
    Link(
        (0.0, 0.0, 1.0),
        (0.20, 0.03, 0.0),
        (0.08, 0.02, 0.0),
        0.5,
        (0.004, 0.005, 0.006),
    ),
)
TIP: tuple[float, float, float] = (0.05, 0.01, 0.0)


def _pinocchio_chain(
    links: tuple[Link, ...] = LINKS,
    tip: tuple[float, float, float] = TIP,
) -> tuple[object, object]:
    """Build the serial chain in Pinocchio with the shared parameters."""
    model = pinocchio.Model()
    parent = 0
    for index, link in enumerate(links):
        placement = pinocchio.SE3(np.eye(3), np.asarray(link.origin, dtype=float))
        joint = model.addJoint(
            parent,
            pinocchio.JointModelRevoluteUnaligned(np.asarray(link.axis, dtype=float)),
            placement,
            f"joint{index}",
        )
        model.appendBodyToJoint(
            joint,
            pinocchio.Inertia(
                link.mass,
                np.asarray(link.com, dtype=float),
                np.diag(link.inertia),
            ),
            pinocchio.SE3.Identity(),
        )
        parent = joint
    model.addFrame(
        pinocchio.Frame(
            "tip",
            parent,
            pinocchio.SE3(np.eye(3), np.asarray(tip, dtype=float)),
            pinocchio.FrameType.OP_FRAME,
        )
    )
    model.gravity.linear = np.array([0.0, 0.0, -GRAVITY])
    return model, model.createData()


def _mujoco_xml(
    links: tuple[Link, ...] = LINKS,
    tip: tuple[float, float, float] = TIP,
) -> str:
    """MJCF for the same serial chain (one body per joint, explicit inertial)."""

    def body(index: int) -> str:
        link = links[index]
        site = (
            f'<site name="tip" pos="{" ".join(map(str, tip))}"/>'
            if index == len(links) - 1
            else ""
        )
        child = body(index + 1) if index + 1 < len(links) else ""
        return (
            f'<body name="link{index}" pos="{" ".join(map(str, link.origin))}">'
            f'<joint name="joint{index}" type="hinge" '
            f'axis="{" ".join(map(str, link.axis))}"/>'
            f'<inertial pos="{" ".join(map(str, link.com))}" mass="{link.mass}" '
            f'diaginertia="{" ".join(map(str, link.inertia))}"/>'
            f"{site}{child}</body>"
        )

    return (
        '<mujoco model="parity_chain">'
        '<compiler angle="radian" autolimits="true"/>'
        f'<option gravity="0 0 -{GRAVITY}" integrator="RK4"/>'
        f"<worldbody>{body(0)}</worldbody></mujoco>"
    )


def _mujoco_chain(
    links: tuple[Link, ...] = LINKS,
    tip: tuple[float, float, float] = TIP,
) -> tuple[object, object]:
    model = mujoco.MjModel.from_xml_string(_mujoco_xml(links, tip))
    return model, mujoco.MjData(model)


def _mujoco_rnea(
    model: object, data: object, q: np.ndarray, v: np.ndarray, a: np.ndarray
) -> np.ndarray:
    """MuJoCo inverse dynamics (``qfrc_inverse``) at ``(q, v, a)``."""
    data.qpos[:] = q
    data.qvel[:] = v
    data.qacc[:] = a
    mujoco.mj_inverse(model, data)
    return np.asarray(data.qfrc_inverse, dtype=float).copy()


def _mujoco_tip_jacobian(model: object, data: object, q: np.ndarray) -> np.ndarray:
    """World-aligned ``[linear; angular]`` Jacobian of the tip site."""
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    linear = np.zeros((3, model.nv))
    angular = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, linear, angular, site)
    return np.vstack([linear, angular])


def _pinocchio_tip_jacobian(model: object, data: object, q: np.ndarray) -> np.ndarray:
    """World-aligned ``[linear; angular]`` Jacobian of the tip frame."""
    pinocchio.computeJointJacobians(model, data, q)
    pinocchio.framesForwardKinematics(model, data, q)
    frame = model.getFrameId("tip")
    return np.asarray(
        pinocchio.getFrameJacobian(
            model, data, frame, pinocchio.ReferenceFrame.LOCAL_WORLD_ALIGNED
        ),
        dtype=float,
    )


@pytest.fixture(scope="module")
def pin_chain() -> tuple[object, object]:
    return _pinocchio_chain()


@pytest.fixture(scope="module")
def mj_chain() -> tuple[object, object]:
    return _mujoco_chain()


@pytest.fixture(
    scope="module",
    params=[0, 1, 2, 3],
    ids=lambda index: f"state{index}",
)
def state(request: pytest.FixtureRequest) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A deterministic ``(q, v, a)`` draw; four independent 3-DOF samples."""
    rng = np.random.default_rng(20261214 + request.param)
    return (
        rng.uniform(-np.pi, np.pi, len(LINKS)),
        rng.normal(size=len(LINKS)),
        rng.normal(size=len(LINKS)),
    )


def test_models_share_configuration_and_velocity_dimensions(
    pin_chain: tuple[object, object], mj_chain: tuple[object, object]
) -> None:
    pin_model, _ = pin_chain
    mj_model, _ = mj_chain
    assert (pin_model.nq, pin_model.nv) == (len(LINKS), len(LINKS))
    assert (mj_model.nq, mj_model.nv) == (pin_model.nq, pin_model.nv)


def test_rnea_agrees_at_solver_precision(
    pin_chain: tuple[object, object],
    mj_chain: tuple[object, object],
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """RNEA torques agree; the magnitude assert keeps the comparison non-vacuous."""
    pin_model, pin_data = pin_chain
    mj_model, mj_data = mj_chain
    q, v, a = state
    tau_pinocchio = np.asarray(
        pinocchio.rnea(pin_model, pin_data, q, v, a), dtype=float
    )
    tau_mujoco = _mujoco_rnea(mj_model, mj_data, q, v, a)
    assert np.max(np.abs(tau_pinocchio)) > 0.1
    np.testing.assert_allclose(tau_mujoco, tau_pinocchio, rtol=RTOL, atol=ATOL)


def test_tip_jacobian_agrees_at_solver_precision(
    pin_chain: tuple[object, object],
    mj_chain: tuple[object, object],
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Linear and angular tip Jacobians agree; the tip is genuinely moving."""
    pin_model, pin_data = pin_chain
    mj_model, mj_data = mj_chain
    q, _, _ = state
    jac_pinocchio = _pinocchio_tip_jacobian(pin_model, pin_data, q)
    jac_mujoco = _mujoco_tip_jacobian(mj_model, mj_data, q)
    assert np.max(np.abs(jac_pinocchio)) > 0.1
    np.testing.assert_allclose(jac_mujoco, jac_pinocchio, rtol=RTOL, atol=ATOL)


def test_tip_jacobian_matches_finite_difference_of_tip_position(
    pin_chain: tuple[object, object],
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Independent anchor: ``J_linear @ dq`` is the central difference of the tip."""
    pin_model, pin_data = pin_chain
    q, _, _ = state
    frame = pin_model.getFrameId("tip")
    linear = _pinocchio_tip_jacobian(pin_model, pin_data, q)[:3]
    step = np.random.default_rng(7).normal(size=pin_model.nv) * 1e-6

    def tip_position(q_value: np.ndarray) -> np.ndarray:
        pinocchio.framesForwardKinematics(pin_model, pin_data, q_value)
        # Copy: oMf is reused in place by the next call.
        return np.array(pin_data.oMf[frame].translation, dtype=float, copy=True)

    finite_difference = (tip_position(q + step) - tip_position(q - step)) / 2.0
    np.testing.assert_allclose(linear @ step, finite_difference, rtol=1e-6, atol=1e-9)


def test_rnea_parity_discriminates_a_one_percent_mass_change(
    mj_chain: tuple[object, object],
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """A 1 % mass change must clear the tolerance by orders of magnitude."""
    mj_model, mj_data = mj_chain
    q, v, a = state
    perturbed = tuple(
        dataclasses.replace(link, mass=link.mass * 1.01) if index == 1 else link
        for index, link in enumerate(LINKS)
    )
    bad_model, bad_data = _mujoco_chain(perturbed)
    delta = np.abs(
        _mujoco_rnea(bad_model, bad_data, q, v, a)
        - _mujoco_rnea(mj_model, mj_data, q, v, a)
    )
    assert np.max(delta) > 1e-3


def test_jacobian_parity_discriminates_a_one_centimetre_tip_shift(
    mj_chain: tuple[object, object],
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """A 1 cm tip shift must clear the tolerance by orders of magnitude."""
    mj_model, mj_data = mj_chain
    q, _, _ = state
    shifted_tip = (TIP[0], TIP[1], TIP[2] + 0.01)
    bad_model, bad_data = _mujoco_chain(LINKS, shifted_tip)
    delta = np.abs(
        _mujoco_tip_jacobian(bad_model, bad_data, q)
        - _mujoco_tip_jacobian(mj_model, mj_data, q)
    )
    assert np.max(delta) > 1e-3
