"""Parameter transfer between the two supported double pendulum descriptions."""

import pytest

from src.engines.physics_engines.pendulum.python.motion_matching import (
    DoublePendulumAdapter,
    params_analytical_to_tools,
)
from src.shared.python.simulation_backends.model_params import GolfModelParams

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("enabled", "constrained", "expected_g"),
    [(True, True, 4.9), (True, False, 9.8), (False, True, 0.0)],
)
def test_both_parameter_forms_preserve_the_effective_gravity_and_segments(
    enabled: bool, constrained: bool, expected_g: float
) -> None:
    model = GolfModelParams.default().model_copy(
        update={
            "plane_inclination_deg": 60.0,
            "gravity_enabled": enabled,
            "constrained_to_plane": constrained,
            "gravity_m_s2": 9.8,
            "damping_shoulder": 0.37,
            "damping_wrist": 0.13,
        }
    )
    direct = params_analytical_to_tools(model)
    analytical = model.to_double_pendulum_parameters()
    assert DoublePendulumAdapter.to_tools_params(analytical) == direct
    assert direct.g == pytest.approx(expected_g)
    assert model.upper.length_m == direct.L1
    assert model.lower.length_m == direct.L2
    assert direct.m1 == model.upper.mass_kg
    assert direct.m2 == model.lower.shaft_mass_kg
    assert direct.mClub == model.lower.clubhead_mass_kg
    assert (direct.b1, direct.b2) == (0.37, 0.13)


def test_reverse_mapping_preserves_combined_distal_mass() -> None:
    tools = DoublePendulumAdapter.to_tools_params(GolfModelParams.default())
    concentrated = DoublePendulumAdapter.to_analytical_params(tools)
    lower = concentrated.lower_segment
    assert lower.shaft_mass_kg == 0.0
    assert lower.clubhead_mass_kg == pytest.approx(tools.m2 + tools.mClub)
    assert concentrated.projected_gravity == pytest.approx(tools.g)


@pytest.mark.parametrize("invalid", [None, True, 1.0, {}])
def test_wrong_model_type_is_rejected_at_the_boundary(invalid: object) -> None:
    with pytest.raises(TypeError, match="params"):
        params_analytical_to_tools(invalid)  # type: ignore[arg-type]
