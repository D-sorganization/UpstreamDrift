"""Pendulum simulator scalar validators refuse NaN and both infinities (#16143).

``validation.require_positive`` and ``require_non_negative`` admitted
``+inf`` (``inf > 0`` is true), and the GUI twins in ``controls_utils``
admitted ``NaN`` too (``nan <= 0`` is false). A mass, length, damping or
horizon that is not finite is not a physical input, so each validator must
reject it, while finite boundary values keep their existing behavior.
"""

from __future__ import annotations

import math

import pytest

from src.shared.python.pendulum_simulator import validation
from src.shared.python.pendulum_simulator.gui import controls_utils

pytestmark = pytest.mark.unit

NON_FINITE = [math.nan, math.inf, -math.inf]
VALIDATORS = [
    validation.require_positive.__name__,
    validation.require_non_negative.__name__,
]


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("validator", VALIDATORS)
def test_simulation_validators_reject_non_finite(validator: str, bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        getattr(validation, validator)("mass", bad)


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("validator", VALIDATORS)
def test_gui_validators_reject_non_finite(validator: str, bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        getattr(controls_utils, validator)(bad, "m1")


@pytest.mark.parametrize("bad", NON_FINITE)
def test_require_dt_rejects_non_finite_step_and_horizon(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        validation.require_dt(bad, 1.0)
    with pytest.raises(ValueError, match="finite"):
        validation.require_dt(1e-3, bad)


def test_finite_boundaries_keep_their_contract() -> None:
    validation.require_positive("mass", 1e-300)
    validation.require_non_negative("damping", 0.0)
    validation.require_dt(1e-3, 1.0)
    assert controls_utils.require_positive(2.5, "m1") == 2.5
    assert controls_utils.require_non_negative(0.0, "b1") == 0.0
    with pytest.raises(ValueError, match="positive"):
        validation.require_positive("mass", 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        validation.require_non_negative("damping", -1e-12)
    with pytest.raises(ValueError, match="positive"):
        controls_utils.require_positive(0.0, "m1")
    with pytest.raises(ValueError, match="non-negative"):
        controls_utils.require_non_negative(-1e-12, "b1")


def test_torque_clamp_keeps_inf_sentinel_and_rejects_nan() -> None:
    from src.shared.python.pendulum_simulator.physics import TorqueClamp

    assert TorqueClamp().max_torque1 == math.inf
    assert TorqueClamp(max_torque1=-math.inf).max_torque1 == math.inf
    with pytest.raises(ValueError, match="NaN"):
        TorqueClamp(max_torque1=math.nan)
    with pytest.raises(ValueError, match="positive"):
        TorqueClamp(max_torque2=0.0)
