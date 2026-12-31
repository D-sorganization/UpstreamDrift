"""Exercise the L5/S1 report gate against a static planar reference."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.msk_lift_joint_reaction_report import (
    crosscheck_movement_optimizer_l5s1,
)
from src.shared.python.core.constants import GRAVITY_FLOAT

pytestmark = pytest.mark.unit

_MASS_KG = 50.0
# Upright and stationary means pure compression, with no AP shear or inertia.
_STATIC_N = _MASS_KG * GRAVITY_FLOAT


def _report(
    reactions: tuple[np.ndarray, np.ndarray] | None, lift: str = "squat"
) -> dict[str, Any]:
    targets = SimpleNamespace(
        time_s=np.array([0.0, 0.1, 0.2]),
        bar_mass_kg=10.0,
        body_mass_kg=75.0,
        height_m=1.75,
    )
    return crosscheck_movement_optimizer_l5s1(
        targets, np.zeros(3), reactions, opensim_m_above_kg=_MASS_KG, lift=lift
    )


@pytest.mark.parametrize("channel", ["compression", "ap_shear"])
@pytest.mark.parametrize("residual", [-50.004, -50.0, 49.999, 50.0, 50.004])
def test_compare_peak_magnitudes_before_display_rounding(
    channel: str, residual: float
) -> None:
    compression = np.full(3, _STATIC_N)
    shear = np.zeros(3)
    if channel == "compression":
        compression[1] += residual
    else:
        shear[1] = residual
    report = _report((compression, shear))
    assert report["pre_evaluation_tolerance_n"] == 50.0
    assert report["tolerance_satisfied"] is (abs(residual) <= 50.0)
    assert report[f"aligned_residual_{channel}_max_n"] == pytest.approx(abs(residual))


def test_absent_reaction_is_unassessed() -> None:
    report = _report(None, lift="deadlift")
    assert report["tolerance_satisfied"] is None
    assert report["aligned_residual_compression_max_n"] is None
    assert report["aligned_residual_ap_shear_max_n"] is None


@pytest.mark.parametrize("bad", [np.zeros(1), np.full(3, np.nan), np.full(3, np.inf)])
def test_comparison_requires_one_finite_value_per_observation(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="reaction"):
        _report((np.full(3, _STATIC_N), bad))
    with pytest.raises(ValueError, match="reaction"):
        _report((bad, np.zeros(3)))
