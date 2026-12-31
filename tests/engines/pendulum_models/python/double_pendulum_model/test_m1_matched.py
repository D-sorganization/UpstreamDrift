"""Separate matched algebra checks from descriptive synthetic reduction errors."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from src.engines.pendulum_models.python.double_pendulum_model import (
    DoublePendulumDynamics,
    DoublePendulumParameters,
    DoublePendulumState,
    PlanarHub,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.matched import (
    MatchedModel,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.reduction import (
    extract,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.report import (
    measure,
    synthetic_report,
)
from src.engines.pendulum_models.python.double_pendulum_model.m1.synthetic import (
    example,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("reduced", [False, True])
def test_algebra_at_prescribed_samples(reduced: bool) -> None:
    trajectory = extract(*example())
    parameters = (
        trajectory.parameters if reduced else DoublePendulumParameters.default()
    )
    fixture = MatchedModel(parameters)
    torques = (5.3, -1.2)
    engine = DoublePendulumDynamics(
        parameters, (lambda *_: torques[0], lambda *_: torques[1])
    )
    for sample in trajectory.samples:
        hub = sample.hub
        for motion in (
            PlanarHub(),
            replace(hub, omega_rad_s=0, alpha_rad_s2=0, angle_rad=0),
            replace(hub, acceleration_m_s2=(0, 0)),
            hub,
        ):
            expected = fixture.acceleration(sample.state, motion, torques)
            actual = engine.derivatives(sample.time_s, sample.state, hub=motion)[2:]
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_zero_acceleration_floor_and_fixture_contracts() -> None:
    params = DoublePendulumParameters.default()
    fixture = MatchedModel(params)
    zero = DoublePendulumState(0, 0, 0, 0)
    assert fixture.acceleration(zero, PlanarHub(), (0, 0)) == pytest.approx(
        (0, 0), abs=1e-10
    )
    with pytest.raises(ValueError):
        fixture.acceleration(replace(zero, phi=0.2), PlanarHub(), (1, 1))
    with pytest.raises(ValueError):
        fixture.acceleration(zero, PlanarHub(), (1, np.nan))
    with pytest.raises(ValueError):
        MatchedModel(
            replace(params, upper_segment=replace(params.upper_segment, mass_kg=-1))
        )


def test_locked_planar_source_has_no_reduction_error() -> None:
    source, mapping = example(planar=True)
    for values in (source.qpos, source.qvel, source.qacc):
        values[:, [5, 8]] = 0
    errors = measure(source, mapping, ("shoulder", "hinge"))
    np.testing.assert_allclose(errors.torque_nm, 0, atol=1e-9)
    np.testing.assert_allclose(errors.acceleration_rad_s2, 0, atol=1e-8)
    np.testing.assert_allclose(errors.out_of_plane_m, 0, atol=1e-12)


def test_publish_errors_without_acceptance_labels() -> None:
    report = synthetic_report()
    assert report == Path(__file__).with_name("m1_reduction_report.json").read_text(
        encoding="utf-8"
    )
    result = json.loads(report)
    assert result["inertia_status"] == "inertia unqualified"
    assert result["sample_count"] == 13
    assert result["out_of_plane_m"]["rms"] == pytest.approx(0.044702872737475106)
    for metric in ("torque_residual_nm", "one_step_acceleration_error_rad_s2"):
        assert len(result[metric]["rms"]) == 2
        assert np.all(np.asarray(result[metric]["rms"]) > 0)
    assert "pass" not in report.lower() and "fail" not in report.lower()


def test_wrong_source_coordinates_raise() -> None:
    source, mapping = example()
    for joints in (
        ("right", "hinge"),
        ("elbow", "hinge"),
        ("elbow", "elbow"),
        ("shoulder", "missing"),
    ):
        with pytest.raises(ValueError):
            measure(source, mapping, joints)
