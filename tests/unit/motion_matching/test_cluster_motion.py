"""Physical and observability contracts for rigid-extension comparisons."""

from dataclasses import asdict
import json

import numpy as np
import pytest

from src.shared.python.motion_matching.cluster_motion import compare_clusters

pytestmark = pytest.mark.unit


def trial():
    """A rigid one-metre offset rotating and translating with its grip."""
    base = np.array([[0.02, 0, 0], [-0.01, 0.04, 0], [-0.01, -0.04, 0]])
    spin = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotation = np.stack([np.eye(3), spin, spin @ spin])
    origin = np.arange(9).reshape(3, 1, 3)
    grip = base @ rotation + origin
    head = (base + [1.0, 0.0, 0.0]) @ rotation + origin
    return np.array([0.08, 0.081, 0.097]), grip, head


def test_moving_rigid_club_gives_zero_even_with_world_motion():
    t, g, h = trial()
    result = compare_clusters(t, g, h)
    assert result.reference == 0
    assert result.span_m == pytest.approx(1)
    assert [r.time_s for r in result.samples] == t.tolist()
    for row in result.samples:
        for key, value in asdict(row).items():
            if key != "time_s":
                assert value == pytest.approx(0, abs=1e-10), key


def test_known_displacement_and_independent_rotation():
    t, g, h = trial()
    h[1] = 2 * h[1].mean(axis=0) - h[1] + [0.004, 0.003, 0.0]
    row = compare_clusters(t, g, h).samples[1]
    assert row.offset_m == pytest.approx(0.005)
    assert row.axial_m == pytest.approx(-0.003)
    assert row.transverse_m == pytest.approx(0.004)
    assert row.angle_rad == pytest.approx(np.pi)
    assert row.grip_rms_m == pytest.approx(0, abs=1e-12)
    assert row.head_rms_m == pytest.approx(0, abs=1e-12)


def test_reference_is_an_actual_joint_observation_and_can_be_changed():
    t, g, h = trial()
    h[0, 0] = np.nan
    h[1, :, 2] += 0.03
    result = compare_clusters(t, g, h)
    assert result.reference == 1
    assert result.samples[0].offset_m is None
    assert result.samples[0].head_rms_m is None
    assert result.samples[0].grip_rms_m is not None
    assert result.samples[2].offset_m == pytest.approx(0.03)
    reset = compare_clusters(t, g, h, reference=2)
    assert reset.samples[2].offset_m == pytest.approx(0, abs=1e-12)
    assert reset.samples[1].offset_m == pytest.approx(0.03)
    with pytest.raises(ValueError):
        compare_clusters(t, g, h, reference=0)


@pytest.mark.parametrize(
    "gap",
    [
        np.full((3, 3), np.nan),
        np.zeros((3, 3)),
        np.diag([1, 0, 0]),
        np.diag([1, 1e-12, 0]),
    ],
)
def test_missing_and_degenerate_grip_remain_gaps_without_bridging(gap):
    t, g, h = trial()
    g[1] = gap
    result = compare_clusters(t, g, h)
    row = result.samples[1]
    assert row.grip_rms_m is None and row.head_rms_m is not None
    assert row.angle_rad is row.offset_m is row.transverse_m is row.axial_m is None
    assert result.samples[2].offset_m is not None
    json.dumps(asdict(result), allow_nan=False)


def test_fit_residual_is_separate_from_head_centroid_change():
    t, g, h = trial()
    h[2, 0, 1] += 0.006
    h[2, 1, 1] -= 0.006
    row = compare_clusters(t, g, h).samples[2]
    assert row.head_rms_m > 0.001
    assert row.offset_m == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("index", [-1, True, 1.2, 3])
def test_invalid_reference(index):
    with pytest.raises(ValueError):
        compare_clusters(*trial(), reference=index)


@pytest.mark.parametrize(
    "clock",
    [[1, 2], [1, 1, 2], [1, 0.5, 2], [0, 1, np.inf], [0, 1, np.nan], ["1", "2", "3"]],
)
def test_invalid_clock(clock):
    _, g, h = trial()
    with pytest.raises(ValueError):
        compare_clusters(clock, g, h)


def test_no_reference_no_span_infinite_and_wrong_dimensions_rejected():
    t, g, h = trial()
    for grip in [
        g[:2],
        g[:, :, 0],
        g.astype(complex),
        np.full_like(g, np.nan),
        np.full_like(g, np.inf),
        h.copy(),
    ]:
        with pytest.raises(ValueError):
            compare_clusters(t, grip, h)
