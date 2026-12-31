"""M1 inertial reduction, projected motion and reproducibility contracts."""

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from src.engines.pendulum_models.python.double_pendulum_model import (
    DoublePendulumDynamics,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.reduction import (
    extract,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.synthetic import (
    example,
)

pytestmark = pytest.mark.unit


def test_export_provenance() -> None:
    source, mapping = example()
    reduced = extract(source, mapping)
    encoded = reduced.to_json()
    record = json.loads(encoded)
    assert record["inertia_status"] == "inertia unqualified"
    assert record["source_model_sha256"] == sha256(source.xml.encode()).hexdigest()
    assert record["schema"] == "upstreamdrift/m1/1"
    assert record["extractor_revision"]
    assert record["reference_qpos"] == source.reference_qpos.tolist()
    assert len(record["samples"]) == len(source.time_s)
    assert record["units"] and record["frames"]
    assert record["mapping"]["excluded_trail"] == list(mapping.excluded_trail)


def test_plane_and_prescribed_motion() -> None:
    source, mapping = example(planar=True)
    reduced = extract(source, mapping)
    assert reduced.out_of_plane_rms_m < 1e-13
    assert extract(*example()).out_of_plane_rms_m > 1e-4
    for i, sample in enumerate(reduced.samples):
        hub = sample.hub
        np.testing.assert_allclose(hub.velocity_m_s, source.qvel[i, :2], atol=1e-12)
        np.testing.assert_allclose(
            hub.acceleration_m_s2, source.qacc[i, :2], atol=1e-12
        )
        assert hub.angle_rad == pytest.approx(source.qpos[i, 2])
        assert hub.omega_rad_s == pytest.approx(source.qvel[i, 2])
        assert hub.alpha_rad_s2 == pytest.approx(source.qacc[i, 2])


def test_locked_spatial_inertias_feed_existing_engine() -> None:
    reduced = extract(*example(planar=True))
    arm = reduced.parameters.upper_segment
    club = reduced.parameters.lower_segment
    assert arm.mass_kg == pytest.approx(4.0)
    assert arm.length_m == pytest.approx(0.7)
    assert arm.center_of_mass_distance == pytest.approx((2.5 * 0.2 + 1.5 * 0.55) / 4)
    assert arm.inertia_about_proximal_joint == pytest.approx(
        0.04 + 0.02 + 2.5 * 0.2**2 + 1.5 * 0.55**2
    )
    assert club.total_mass == pytest.approx(0.4)
    assert club.center_of_mass_distance == pytest.approx(0.75)
    assert club.inertia_about_proximal_joint == pytest.approx(
        0.017 + 0.001 + 0.2 * 0.5**2 + 0.2
    )
    engine = DoublePendulumDynamics(reduced.parameters)
    for q in np.linspace(-np.pi, np.pi):
        assert np.linalg.eigvalsh(engine.mass_matrix(q)).min() > 0


@pytest.mark.parametrize("field", ["time_s", "reference_qpos", "qpos", "qvel", "qacc"])
def test_finite_shapes(field: str) -> None:
    source, mapping = example()
    values = getattr(source, field).copy()
    for bad in (values[:-1], np.full_like(values, np.nan)):
        with pytest.raises(ValueError):
            extract(replace(source, **{field: bad}), mapping)


def test_ambiguous_inputs_raise() -> None:
    source, mapping = example()
    for invalid in (
        replace(source, frame="body"),
        replace(source, units="cm"),
        replace(source, time_s=-source.time_s),
        replace(source, qpos=np.zeros_like(source.qpos)),
    ):
        with pytest.raises(ValueError):
            extract(invalid, mapping)
    with pytest.raises(ValueError):
        extract(source, replace(mapping, lead=mapping.lead + mapping.excluded_trail))


def test_locked_pose_changes_geometry_but_trail_mass_is_excluded() -> None:
    source, mapping = example(planar=True)
    base = extract(source, mapping)
    pose = source.reference_qpos.copy()
    pose[5] = 0.4
    bent = extract(replace(source, reference_qpos=pose), mapping)
    assert bent.parameters.upper_segment.length_m == pytest.approx(
        np.sqrt(0.4**2 + 0.3**2 + 2 * 0.4 * 0.3 * np.cos(0.4))
    )
    heavier = replace(source, xml=source.xml.replace('mass="2"', 'mass="3"'))
    other = extract(heavier, mapping)
    assert other.source_model_sha256 != base.source_model_sha256
    assert other.parameters == base.parameters


def test_analytic_joint_derivatives_across_angle_wrap() -> None:
    source, mapping = example(planar=True)
    # Lock both elbows and rotate the whole swing through the atan2 cut.
    for values in (source.qpos, source.qvel, source.qacc):
        values[:, [5, 8]] = 0
    source.qpos[:, 2] += np.pi
    result = extract(source, mapping)
    for i, sample in enumerate(result.samples):
        assert sample.hub.angle_rad == pytest.approx(source.qpos[i, 2])
        assert (sample.state.theta1, sample.state.theta2) == pytest.approx(
            source.qpos[i, [4, 6]]
        )
        assert (sample.state.omega1, sample.state.omega2) == pytest.approx(
            source.qvel[i, [4, 6]]
        )
        assert sample.acceleration_rad_s2 == pytest.approx(source.qacc[i, [4, 6]])


def test_reject_invalid_geometry_and_provenance() -> None:
    source, mapping = example()
    for invalid in (
        replace(mapping, sites=("hub", "wrist", "down", "tip")),
        replace(mapping, sites=("hub", "down", "wrist", "unknown")),
        replace(mapping, club=("unknown",)),
        replace(mapping, lead=()),
    ):
        with pytest.raises(ValueError):
            extract(source, invalid)
    for xml in (
        '<mujoco><include file="unhashed.xml"/></mujoco>',
        source.xml.replace("-9.80665", "0"),
        source.xml.replace('mass="2.5"', 'mass="-2.5"'),
    ):
        with pytest.raises(ValueError):
            extract(replace(source, xml=xml), mapping)
