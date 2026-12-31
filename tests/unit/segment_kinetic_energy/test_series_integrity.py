"""Energy peaks must describe finite samples on the provider's clock."""

import math
from typing import ClassVar

import numpy as np
import pytest

from src.shared.python.segment_kinetic_energy import (
    SegmentKineticEnergyFrame,
    SegmentKineticEnergySample,
    SegmentKineticEnergySeries,
)

pytestmark = pytest.mark.unit


def _sample(trans: float, rot: float, total: float) -> SegmentKineticEnergySample:
    return SegmentKineticEnergySample("link", 1, (0, 0, 0), trans, rot, total)


@pytest.mark.parametrize(
    ("trans", "rot", "total"),
    [
        (math.nan, 0, 1),
        (1, math.inf, math.inf),
        (1, 0, math.inf),
        (True, 0, 1),
        (10**400, 0, 1),
        (1e308, 1e308, 1e308),
    ],
)
def test_invalid_energy_cannot_satisfy_the_sum_check(
    trans: float, rot: float, total: float
) -> None:
    with pytest.raises(ValueError):
        _sample(trans, rot, total)


@pytest.mark.parametrize("value", [True, math.nan, -math.inf, 10**400])
def test_frame_rejects_invalid_timestamp_and_system_energy(value: float) -> None:
    with pytest.raises(ValueError, match="time_s"):
        SegmentKineticEnergyFrame(1, value, "test", ())
    with pytest.raises(ValueError, match="system_kinetic_j"):
        SegmentKineticEnergyFrame(1, 0, "test", (), system_kinetic_j=value)


@pytest.mark.parametrize(("engine", "time_s"), [("drake", 1.0), ("mujoco", 0.5)])
def test_series_checks_provenance_of_later_frames(engine: str, time_s: float) -> None:
    first = SegmentKineticEnergyFrame(1, 0, "mujoco", ())
    second = SegmentKineticEnergyFrame(1, time_s, engine, ())
    with pytest.raises(ValueError, match="engine|time"):
        SegmentKineticEnergySeries((0, 1), "mujoco", (first, second))


class _Provider:
    ENGINE: ClassVar[str] = "synthetic"

    def frame_at(
        self, qpos: object, qvel: object, *, time_s: float = 0.0
    ) -> SegmentKineticEnergyFrame:
        energy = 1.0 if time_s < 0 else 2.0
        return SegmentKineticEnergyFrame(
            1, time_s, self.ENGINE, (_sample(energy, 0, energy),)
        )


def test_trajectory_keeps_the_first_peak_time_on_a_tie() -> None:
    states = np.zeros((3, 1))
    series = SegmentKineticEnergySeries.from_trajectory(
        _Provider(), np.array([-0.1, 0.0, 0.3]), states, states
    )
    (peak,) = series.peak_totals()
    assert (peak.body, peak.peak_total_j, peak.peak_time_s) == ("link", 2.0, 0.0)


@pytest.mark.parametrize(
    "times", [np.array([True, False]), np.array([0, 10**400], dtype=object)]
)
def test_trajectory_cannot_coerce_bad_times_into_valid_frames(
    times: np.ndarray,
) -> None:
    states = np.zeros((2, 1))
    with pytest.raises(ValueError, match="time"):
        SegmentKineticEnergySeries.from_trajectory(_Provider(), times, states, states)
