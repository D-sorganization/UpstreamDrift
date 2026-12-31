"""Direct tests for NM-02 channel finalization using only synthetic buffers."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from src.shared.python.data_io.dataset_generator.channel_finalize import (
    assemble_finalized_buffers,
    build_channel_evidence,
    drop_if_failed,
    evidence_for,
    finalize_channels,
)
from src.shared.python.data_io.dataset_generator.config import GeneratorConfig
from src.shared.python.data_io.dataset_generator.labels import (
    ChannelAvailability,
    ModelDoFLayout,
)

pytestmark = pytest.mark.unit

Buffers = dict[str, np.ndarray | None]
Trackers = dict[str, bool]

# Use distinct frame, q, v, u and contact counts to expose dimension swaps.
_LAYOUT = ModelDoFLayout(n_q=5, n_v=4, n_u=1, n_force=6)
_OPTIONAL_LABELS = {
    "interval_accelerations": "interval_accelerations",
    "native_accelerations": "native_accelerations",
    "mass_matrices": "mass_matrices",
    "bias_forces": "bias_forces",
    "gravity": "gravity_forces",
    "contact": "contact_forces",
}
_AUXILIARY = ("drift", "control_accel", "kinetic_energy", "potential_energy")


@pytest.fixture
def buffers() -> Buffers:
    return {
        "times": np.array([0.0, 0.5]),
        "positions": np.arange(10.0).reshape(2, 5),
        "velocities": np.arange(10.0, 18.0).reshape(2, 4),
        "requested_controls": np.array([[8.0], [-8.0]]),
        "applied_controls": np.array([[1.0], [-1.0]]),
        "interval_accelerations": np.full((2, 4), 2.5),
        "native_accelerations": np.full((2, 4), -3.0),
        "mass_matrices": np.stack([np.eye(4), 2.0 * np.eye(4)]),
        "bias_forces": np.full((2, 4), 7.0),
        "gravity": np.full((2, 4), -9.0),
        "contact": np.zeros((2, 3)),
        "drift": np.full((2, 4), 0.75),
        "control_accel": np.full((2, 4), -0.25),
        "kinetic_energy": np.array([1.0, 2.0]),
        "potential_energy": np.array([3.0, 4.0]),
    }


@pytest.fixture
def trackers() -> Trackers:
    return dict.fromkeys((*_OPTIONAL_LABELS, *_AUXILIARY, "applied_controls"), False)


@pytest.fixture
def config() -> GeneratorConfig:
    return GeneratorConfig(
        num_samples=1,
        duration=1.0,
        timestep=0.5,
        record_mass_matrix=True,
        record_bias_forces=True,
        record_gravity=True,
        record_contact_forces=True,
        record_drift_control=True,
    )


def test_finalized_values_and_evidence_match_each_source(
    config: GeneratorConfig, buffers: Buffers, trackers: Trackers
) -> None:
    original = deepcopy(buffers)
    evidence, kept = finalize_channels(config, buffers, trackers, _LAYOUT, n_steps=2)

    assert kept.keys() == original.keys()
    for key, values in original.items():
        np.testing.assert_array_equal(kept[key], values, strict=True, err_msg=key)

    # These are the expected shapes and meanings, independent of returned values.
    expected = {
        "positions": ((2, 5), "rad_or_m", "configuration coordinates"),
        "velocities": ((2, 4), "rad_s_or_m_s", "tangent velocities"),
        "requested_controls": ((2, 1), "N_m_or_N", "before saturation"),
        "applied_controls": ((2, 1), "N_m_or_N", "after saturation"),
        "interval_accelerations": ((2, 4), "rad_s2_or_m_s2", "finite-difference"),
        "native_accelerations": ((2, 4), "rad_s2_or_m_s2", "instantaneous native"),
        "mass_matrices": ((2, 4, 4), "kg_m2", "M(q)"),
        "bias_forces": ((2, 4), "N_m_or_N", "h(q,v)"),
        "gravity_forces": ((2, 4), "N_m_or_N", "gravity"),
        "contact_forces": ((2, 3), "N", "contact"),
    }
    for name, (shape, units, source) in expected.items():
        label = evidence[name]
        assert label.name == name
        assert label.availability is ChannelAvailability.AVAILABLE
        assert label.shape == shape
        assert label.units == units
        assert source in label.semantic
        assert label.notes == ""


@pytest.mark.parametrize("failed", [*_OPTIONAL_LABELS, *_AUXILIARY])
def test_one_failed_recording_drops_only_its_buffer(
    config: GeneratorConfig, buffers: Buffers, trackers: Trackers, failed: str
) -> None:
    trackers[failed] = True
    original = deepcopy(buffers)
    kept = assemble_finalized_buffers(config, buffers, trackers)

    assert kept[failed] is None
    for key, values in original.items():
        if key != failed:
            np.testing.assert_array_equal(kept[key], values, strict=True, err_msg=key)


@pytest.mark.parametrize(("key", "name"), _OPTIONAL_LABELS.items())
def test_requested_but_missing_has_no_shape_even_without_a_failure_flag(
    config: GeneratorConfig, buffers: Buffers, trackers: Trackers, key: str, name: str
) -> None:
    buffers[key] = None
    evidence, kept = finalize_channels(config, buffers, trackers, _LAYOUT, n_steps=2)

    assert kept[key] is None
    label = evidence[name]
    assert label.name == name
    assert label.availability is ChannelAvailability.UNAVAILABLE
    assert label.shape is None
    assert label.notes


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("interval_accelerations", "channel unavailable"),
        ("native_accelerations", "channel unavailable"),
        ("mass_matrices", "mass matrix"),
        ("bias_forces", "bias forces"),
        ("gravity", "gravity forces"),
        ("contact", "contact"),
    ],
)
def test_failure_flag_overrides_stale_values_for_just_that_channel(
    config: GeneratorConfig, buffers: Buffers, trackers: Trackers, key: str, reason: str
) -> None:
    trackers[key] = True
    labels = build_channel_evidence(config, trackers, buffers, _LAYOUT, n_steps=2)

    unavailable = {
        name
        for name, label in labels.items()
        if label.availability is ChannelAvailability.UNAVAILABLE
    }
    assert unavailable == {_OPTIONAL_LABELS[key]}
    failed = labels[_OPTIONAL_LABELS[key]]
    assert failed.shape is None
    assert reason in failed.notes


@pytest.mark.parametrize(
    ("flag", "disabled"),
    [
        ("record_mass_matrix", {"mass_matrices"}),
        ("record_bias_forces", {"bias_forces"}),
        ("record_gravity", {"gravity"}),
        ("record_contact_forces", {"contact"}),
        ("record_drift_control", {"drift", "control_accel"}),
    ],
)
def test_disabled_recording_ignores_stale_values_and_leaves_others_available(
    config: GeneratorConfig,
    buffers: Buffers,
    trackers: Trackers,
    flag: str,
    disabled: set[str],
) -> None:
    setattr(config, flag, False)
    evidence, kept = finalize_channels(config, buffers, trackers, _LAYOUT, n_steps=2)

    assert {key for key, data in kept.items() if data is None} == disabled
    for key, name in _OPTIONAL_LABELS.items():
        label = evidence[name]
        if key in disabled:
            assert label.availability is ChannelAvailability.NOT_REQUESTED
            assert label.shape is None
            assert "not requested" in label.notes
        else:
            assert label.availability is ChannelAvailability.AVAILABLE


@pytest.mark.parametrize(
    "partial",
    [
        pytest.param(np.empty((0, 3)), id="empty"),
        pytest.param(np.zeros((1, 3)), id="one-frame-short"),
        pytest.param(np.ones((3, 3)), id="one-frame-long"),
        pytest.param(np.ones((2, 2)), id="missing-component"),
        pytest.param(np.zeros((2, 3)), id="zero-prefill"),
        pytest.param(np.array([[1, 2, 3], [4, np.nan, 6]]), id="nan"),
        pytest.param(np.array([[1, 2, 3], [4, np.inf, 6]]), id="positive-infinity"),
        pytest.param(np.array([[1, 2, 3], [4, -np.inf, 6]]), id="negative-infinity"),
    ],
)
def test_failed_contact_never_publishes_partial_or_prefilled_values(
    config: GeneratorConfig, buffers: Buffers, trackers: Trackers, partial: np.ndarray
) -> None:
    # The recorder signaled failure. Finalization must discard the whole channel.
    trackers["contact"] = True
    buffers["contact"] = partial
    evidence, kept = finalize_channels(config, buffers, trackers, _LAYOUT, n_steps=2)

    assert kept["contact"] is None
    label = evidence["contact_forces"]
    assert label.availability is ChannelAvailability.UNAVAILABLE
    assert label.shape is None
    assert label.units == "N"
    assert "contact" in label.notes
    assert evidence["gravity_forces"].availability is ChannelAvailability.AVAILABLE


def test_evidence_distinguishes_failed_unrequested_and_valid_zero(
    config: GeneratorConfig, buffers: Buffers, trackers: Trackers
) -> None:
    config.record_gravity = False
    trackers["gravity"] = True
    trackers["native_accelerations"] = True

    labels, kept = finalize_channels(config, buffers, trackers, _LAYOUT, n_steps=2)

    assert kept["gravity"] is None
    assert kept["native_accelerations"] is None
    np.testing.assert_array_equal(kept["contact"], np.zeros((2, 3)), strict=True)
    assert labels["gravity_forces"].availability is ChannelAvailability.NOT_REQUESTED
    native = labels["native_accelerations"]
    assert native.availability is ChannelAvailability.UNAVAILABLE
    assert native.shape is None
    assert "instantaneous" in native.semantic
    assert "interval" in labels["interval_accelerations"].semantic
    assert (
        labels["interval_accelerations"].availability is ChannelAvailability.AVAILABLE
    )
    contact = labels["contact_forces"]
    assert contact.availability is ChannelAvailability.AVAILABLE
    assert contact.shape == (2, 3)


@pytest.mark.parametrize(
    ("requested", "failed", "status", "reason"),
    [
        (True, False, ChannelAvailability.AVAILABLE, ""),
        (True, True, ChannelAvailability.UNAVAILABLE, "sensor offline"),
        (
            False,
            False,
            ChannelAvailability.NOT_REQUESTED,
            "not requested by GeneratorConfig",
        ),
        (
            False,
            True,
            ChannelAvailability.NOT_REQUESTED,
            "not requested by GeneratorConfig",
        ),
    ],
)
def test_buffer_and_evidence_agree_when_values_are_all_zero(
    requested: bool, failed: bool, status: ChannelAvailability, reason: str
) -> None:
    values = np.zeros((2, 1))
    kept = drop_if_failed(requested, failed, values)
    label = evidence_for(
        name="load",
        requested=requested,
        failed=failed,
        values=values,
        semantic="sensor load",
        units="N",
        shape=(2, 1),
        fail_note="sensor offline",
    )

    assert (label.name, label.semantic, label.units) == ("load", "sensor load", "N")
    assert label.availability is status
    assert label.notes == reason
    if status is ChannelAvailability.AVAILABLE:
        assert label.shape == (2, 1)
        np.testing.assert_array_equal(kept, [[0.0], [0.0]])
    else:
        assert kept is None
        assert label.shape is None


def test_empty_buffers_and_missing_trackers_cannot_produce_evidence(
    config: GeneratorConfig, buffers: Buffers, trackers: Trackers
) -> None:
    with pytest.raises(KeyError):
        finalize_channels(config, {}, trackers, _LAYOUT, n_steps=2)
    del trackers["contact"]
    with pytest.raises(KeyError, match="contact"):
        finalize_channels(config, buffers, trackers, _LAYOUT, n_steps=2)
