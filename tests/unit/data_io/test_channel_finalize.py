"""Channel finalizer evidence must reflect retained buffers (#18264)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.data_io.dataset_generator.channel_finalize import (
    finalize_channels,
)
from src.shared.python.data_io.dataset_generator.config import GeneratorConfig
from src.shared.python.data_io.dataset_generator.labels import (
    ChannelAvailability,
    ModelDoFLayout,
)

pytestmark = pytest.mark.unit

N_STEPS = 2
LAYOUT = ModelDoFLayout(n_q=5, n_v=3, n_u=2)


def _buffers() -> dict[str, np.ndarray | None]:
    return {
        "times": np.array([0.0, 0.1]),
        "positions": np.zeros((N_STEPS, LAYOUT.n_q)),
        "velocities": np.zeros((N_STEPS, LAYOUT.n_v)),
        "requested_controls": np.ones((N_STEPS, LAYOUT.n_u)),
        "applied_controls": np.ones((N_STEPS, LAYOUT.n_u)),
        "interval_accelerations": np.zeros((N_STEPS, LAYOUT.n_v)),
        "native_accelerations": np.zeros((N_STEPS, LAYOUT.n_v)),
        "mass_matrices": np.zeros((N_STEPS, LAYOUT.n_v, LAYOUT.n_v)),
        "bias_forces": np.zeros((N_STEPS, LAYOUT.n_v)),
        "gravity": np.zeros((N_STEPS, LAYOUT.n_v)),
        "contact": np.zeros((N_STEPS, 3)),
        "drift": np.zeros((N_STEPS, LAYOUT.n_v)),
        "control_accel": np.zeros((N_STEPS, LAYOUT.n_v)),
        "kinetic_energy": np.zeros(N_STEPS),
        "potential_energy": np.zeros(N_STEPS),
    }


def _trackers() -> dict[str, bool]:
    return dict.fromkeys(
        (
            "interval_accelerations",
            "native_accelerations",
            "mass_matrices",
            "bias_forces",
            "gravity",
            "contact",
            "drift",
            "control_accel",
            "kinetic_energy",
            "potential_energy",
            "applied_controls",
        ),
        False,
    )


def _finalize(
    buffers: dict[str, np.ndarray | None], trackers: dict[str, bool]
) -> tuple[dict, dict]:
    return finalize_channels(GeneratorConfig(), buffers, trackers, LAYOUT, N_STEPS)


def test_happy_path_buffers_are_available_with_actual_shape() -> None:
    evidence, finalized = _finalize(_buffers(), _trackers())
    assert evidence["positions"].availability is ChannelAvailability.AVAILABLE
    assert evidence["positions"].shape == (N_STEPS, LAYOUT.n_q)
    assert evidence["contact_forces"].availability is ChannelAvailability.AVAILABLE
    assert evidence["contact_forces"].shape == (N_STEPS, 3)
    assert finalized["contact"] is not None


def test_failed_applied_controls_are_not_retained_as_available() -> None:
    buffers = _buffers()
    buffers["applied_controls"] = buffers["requested_controls"].copy()  # type: ignore[union-attr]
    trackers = _trackers()
    trackers["applied_controls"] = True
    evidence, finalized = _finalize(buffers, trackers)
    assert evidence["applied_controls"].availability is ChannelAvailability.UNAVAILABLE
    assert evidence["applied_controls"].shape is None
    assert finalized["applied_controls"] is None


def test_missing_positions_are_not_labeled_available() -> None:
    buffers = _buffers()
    buffers["positions"] = None
    evidence, _finalized = _finalize(buffers, _trackers())
    assert evidence["positions"].availability is ChannelAvailability.UNAVAILABLE
    assert evidence["positions"].shape is None


@pytest.mark.parametrize("shape", [(0, 3), (1, 3), (3, 3), (2, 2)])
def test_wrong_shape_contact_is_unavailable_and_dropped(
    shape: tuple[int, int],
) -> None:
    buffers = _buffers()
    buffers["contact"] = np.zeros(shape)
    evidence, finalized = _finalize(buffers, _trackers())
    assert evidence["contact_forces"].availability is ChannelAvailability.UNAVAILABLE
    assert evidence["contact_forces"].shape is None
    assert finalized["contact"] is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_contact_is_unavailable_and_dropped(bad: float) -> None:
    buffers = _buffers()
    contact = np.zeros((N_STEPS, 3))
    contact[0, 0] = bad
    buffers["contact"] = contact
    evidence, finalized = _finalize(buffers, _trackers())
    assert evidence["contact_forces"].availability is ChannelAvailability.UNAVAILABLE
    assert finalized["contact"] is None


def test_missing_optional_without_failure_does_not_claim_engine_error() -> None:
    buffers = _buffers()
    buffers["gravity"] = None
    evidence, _finalized = _finalize(buffers, _trackers())
    note = evidence["gravity_forces"].notes
    assert evidence["gravity_forces"].availability is ChannelAvailability.UNAVAILABLE
    assert "engine raised" not in note


def test_signaled_failure_discards_malformed_contact() -> None:
    buffers = _buffers()
    buffers["contact"] = np.zeros((3, 3))
    trackers = _trackers()
    trackers["contact"] = True
    evidence, finalized = _finalize(buffers, trackers)
    assert evidence["contact_forces"].availability is ChannelAvailability.UNAVAILABLE
    assert finalized["contact"] is None
