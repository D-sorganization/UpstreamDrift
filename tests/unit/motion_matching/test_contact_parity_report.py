"""Cross-engine force comparisons must use identical independent states."""

import numpy as np
import pytest

from src.shared.python.motion_matching.contact_law import (
    ContactParameters,
    ContactSample,
    GroundPlane,
    contact_parity_report,
    sphere_ground_contact,
)

pytestmark = pytest.mark.unit


def _reference(
    center: np.ndarray, velocity: np.ndarray, radius: float
) -> ContactSample:
    return sphere_ground_contact(
        center,
        velocity,
        radius,
        GroundPlane((0, 0, 1), 0),
        ContactParameters(1000, 0.5, 0.8, 0.5, 0, 0.1),
    )


@pytest.mark.parametrize("field", ["normal_force_n", "friction_force_n"])
@pytest.mark.parametrize("bad", [np.full(3, np.nan), np.full(3, np.inf), np.zeros(1)])
@pytest.mark.parametrize("first", [True, False])
def test_invalid_forces_never_count_as_agreement(
    field: str, bad: np.ndarray, first: bool
) -> None:
    def invalid(c: np.ndarray, v: np.ndarray, r: float) -> ContactSample:
        sample = _reference(c, v, r)
        if field == "normal_force_n":
            return sample._replace(normal_force_n=bad)
        return sample._replace(friction_force_n=bad)

    adapters = {"broken": invalid, "valid": _reference}
    if not first:
        adapters = dict(reversed(adapters.items()))
    with pytest.raises(ValueError, match=f"broken.*{field}"):
        contact_parity_report(adapters, [(np.zeros(3), np.zeros(3))], radius=0.02)


def test_each_adapter_sees_the_original_state() -> None:
    def reusing_inputs(c: np.ndarray, v: np.ndarray, r: float) -> ContactSample:
        sample = _reference(c, v, r)
        c[:] = 1
        v[:] = 0
        return sample

    center = np.zeros(3)
    velocity = np.array([1.0, 0, 0])
    report = contact_parity_report(
        {"reference": reusing_inputs, "other": _reference},
        [(center, velocity)],
        radius=0.02,
    )
    assert report["penetrating_states"] == 1
    assert report["max_normal_force_difference_n"]["other"] == 0
    assert report["max_friction_force_difference_n"]["other"] == 0
    np.testing.assert_array_equal(center, np.zeros(3))
    np.testing.assert_array_equal(velocity, [1, 0, 0])


def test_shared_force_buffer_cannot_hide_adapter_disagreement() -> None:
    buffer = np.zeros(3)

    def write_force(c: np.ndarray, v: np.ndarray, r: float) -> ContactSample:
        buffer[2] += 4
        return _reference(c, v, r)._replace(normal_force_n=buffer)

    report = contact_parity_report(
        {"ref": write_force, "other": write_force},
        [(np.zeros(3), np.zeros(3))],
        radius=0.02,
    )
    assert report["max_normal_force_difference_n"]["other"] == 4


def test_nan_reference_depth_cannot_be_counted_as_flight() -> None:
    def invalid(c: np.ndarray, v: np.ndarray, r: float) -> ContactSample:
        return _reference(c, v, r)._replace(penetration_m=np.nan)

    with pytest.raises(ValueError, match="broken.*penetration_m"):
        contact_parity_report(
            {"broken": invalid, "ok": _reference},
            [(np.zeros(3), np.zeros(3))],
            radius=0.02,
        )


@pytest.mark.parametrize("magnitude", [1e-200, 1e200])
def test_resolvable_force_difference_is_preserved(magnitude: float) -> None:
    def biased(c: np.ndarray, v: np.ndarray, r: float) -> ContactSample:
        return _reference(c, v, r)._replace(
            friction_force_n=np.array([magnitude, 0, 0])
        )

    report = contact_parity_report(
        {"ok": _reference, "biased": biased}, [(np.zeros(3), np.zeros(3))], radius=0.02
    )
    assert report["max_friction_force_difference_n"]["biased"] == magnitude
