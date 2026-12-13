"""Independent pointwise oracles for ADR-0062, issue #16152."""

import numpy as np
import pytest

from src.shared.python.simulation_backends import constrained_ztcf_zvcf as loops
from src.shared.python.simulation_backends import ztcf_zvcf as affine

pytestmark = [pytest.mark.unit, pytest.mark.scientific]


def close(actual: np.ndarray, expected: object) -> None:
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)


def test_rigid_pendulum() -> None:
    """Horizontal reference, positive y rotation, gravity along negative z."""
    q = np.array([np.pi / 3])
    gravity = -2 * 9.80665 * 0.5 * np.cos(q)
    result = affine.decompose_affine_unconstrained(
        q=q,
        v=[2],
        tau=[1.8],
        mass_matrix=[[0.1 + 2 * 0.5**2]],
        actuation_matrix=[[1]],
        bias_and_passive_forces=gravity + 0.3 * 2,
        static_bias_forces=gravity,
    )
    assert (result.ztcf_id, result.zvcf_id, result.zvbl_id, result.zvcp_id) == (
        "ztcf/1",
        "zvcf/2",
        "zvbl/1",
        "zvcp/1",
    )
    close(result.a_ztcf, [4.303325 / 0.6])
    close(result.a_zvcf, [3])
    close(result.a_full, [6.103325 / 0.6])
    close(result.a_zvbl, [4.903325 / 0.6])
    close(result.a_zvcp, [6.703325 / 0.6])
    close(result.a_curvature, [0])


@pytest.mark.parametrize("torque", [4, 0])
def test_flexible_shaft_with_preload(torque: int) -> None:
    static = (50 * (0.2 - 0.05) + 3) * np.array([1, -1])
    result = affine.decompose_affine_unconstrained(
        q=[0.2, 0.05],
        v=[1, -0.4],
        tau=[torque],
        mass_matrix=np.diag([0.4, 0.2]),
        actuation_matrix=[[1], [0]],
        static_bias_forces=static,
        bias_and_passive_forces=static + 1.5 * 1.4 * np.array([1, -1]),
    )
    close(result.a_ztcf, [-31.5, 63])
    close(result.a_zvcf, [torque / 0.4, 0])
    close(result.a_full, [(torque - 12.6) / 0.4, 63])
    close(result.a_zvbl, [-26.25, 52.5])
    close(result.a_zvcp, [(torque - 10.5) / 0.4, 52.5])
    close(result.a_ztcf + result.a_zvcf, result.a_full)


def test_four_bar_unequal_inertias() -> None:
    """Twice differentiate the 0.5, 1, 0.5 m loop with 1 m ground."""
    q = [np.pi / 2, np.arctan2(-4, 3), np.arctan2(-3, -4)]
    jac = np.array([[-0.5, 0.8, -0.3], [0, 0.6, 0.4]])
    curvature = np.array([-0.96, -1.92])
    result = loops.decompose_affine_constrained(
        q=q,
        v=[2, 0.8, -1.2],
        tau=[1, -0.5],
        operators=loops.AffineOperators(
            mass_matrix=np.diag([1, 2.5, 0.5]),
            actuation_matrix=[[1, 0], [0, 0], [0, 1]],
            constraint_jacobian=jac,
        ),
        jdot_v=curvature,
        static_bias_forces=np.zeros(3),
        bias_and_passive_forces=np.zeros(3),
    )
    # Rational elimination of the two closure rows and tangent [5, 2, -3].
    drift = np.array([-336, 624, 960]) / 395
    control = np.array([65, 26, -39]) / 79
    close(result.a_ztcf, drift)
    close(result.a_curvature, drift)
    close(result.a_zvcf, control)
    close(result.a_full, np.array([-11, 754, 765]) / 395)
    close(jac @ result.a_zvcf, np.zeros(2))
    close(jac @ result.a_ztcf, -curvature)
    close(result.a_zvcp, control)


def test_contracts() -> None:
    with pytest.raises(affine.ZvcfNonSPDError):
        loops.constraint_operators([[1, 2], [2, 1]], np.empty((0, 2)))
    for bad in (True, np.bool_(False), np.inf, np.nan):
        with pytest.raises(affine.ZvcfNonFiniteInputError):
            loops.constraint_operators(np.eye(2), [[1, bad]])
    with pytest.raises(affine.ZvcfShapeMismatchError):
        loops.constraint_operators(np.eye(2), [[1], [0]])
    with pytest.raises(affine.ZvcfUnsupportedError):
        affine.ZvcfCapabilitySpec(
            "unsupported", False, False, "muscle"
        ).require_supported()
    with pytest.raises(affine.ZvcfActiveSetMismatchError):
        affine.ZvcfCapabilitySpec("same_branch", True, True, "").require_supported(
            active_set=(1,), zero_active_set=(2,)
        )


def test_fixed_state_guards() -> None:
    for bad in ([False], [np.nan], [np.inf]):
        with pytest.raises(affine.ZvcfNonFiniteInputError):
            affine.validate_affine_inputs(bad, [0], [0], [[1]], 1)
    with pytest.raises(affine.ZvcfShapeMismatchError):
        affine.validate_affine_inputs([0, 0], [0], [0], [[1]], 1)
    with pytest.raises(affine.ZvcfUnsupportedError):
        affine.ZvcfCapabilitySpec(
            "direct_operator", True, False, ""
        ).require_supported()
    affine.ZvcfCapabilitySpec("same_branch", False, True, "").require_supported(
        active_set=(), zero_active_set=()
    )
