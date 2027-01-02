"""Finite-input guards reject infinite/NaN margin, dt, clock, threshold (#18265)."""

from __future__ import annotations

import pytest

from src.shared.python.grip_contact import (
    condition_trajectory,
    detect_ik_outliers,
    first_discontinuity_time,
)
from src.shared.python.grip_contact.grip_loss_config import GripBreakawayThresholds
from src.shared.python.grip_contact.grip_loss_state import (
    _PatchRuntime,
    advance_patch_state,
)

pytestmark = pytest.mark.unit

NAMES = ["TranslationInputX", "ElbowInput", "WristInput"]

THRESHOLDS = GripBreakawayThresholds(
    slip_enter_margin=0.0,
    slip_exit_margin=0.06,
    release_enter_margin=-0.15,
    min_slip_dwell_s=0.004,
    min_release_dwell_s=0.004,
)


@pytest.mark.parametrize("margin", [float("-inf"), float("inf"), float("nan")])
def test_advance_patch_state_rejects_nonfinite_margin(margin: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        advance_patch_state(_PatchRuntime(), margin, dt_s=0.002, thresholds=THRESHOLDS)


@pytest.mark.parametrize(
    "dt_s", [float("inf"), float("-inf"), float("nan"), 0.0, -0.002]
)
def test_advance_patch_state_rejects_nonfinite_or_nonpositive_dt(dt_s: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        advance_patch_state(_PatchRuntime(), 0.0, dt_s=dt_s, thresholds=THRESHOLDS)


def _flat_q():
    import numpy as np

    return np.zeros((5, 3), dtype=float)


@pytest.mark.parametrize(
    "clock",
    [
        [0.0, float("nan"), 2.0, 3.0, 4.0],
        [0.0, 1.0, float("inf"), 3.0, 4.0],
        [0.0, 1.0, 2.0, 3.0, float("nan")],
    ],
)
def test_condition_trajectory_rejects_nonfinite_clock(clock: list[float]) -> None:
    import numpy as np

    with pytest.raises(ValueError, match="strictly increasing"):
        condition_trajectory(np.asarray(clock, dtype=float), _flat_q(), NAMES)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), float("-inf")])
def test_detect_ik_outliers_rejects_nonfinite_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        detect_ik_outliers(_flat_q(), NAMES, threshold_rad=threshold)


def test_condition_trajectory_rejects_nonfinite_threshold_kwarg() -> None:
    import numpy as np

    t = np.arange(5, dtype=float)
    with pytest.raises(ValueError, match="positive"):
        condition_trajectory(t, _flat_q(), NAMES, threshold_rad=float("nan"))


@pytest.mark.parametrize("jump_rad", [float("nan"), float("inf")])
def test_first_discontinuity_rejects_nonfinite_jump(jump_rad: float) -> None:
    import numpy as np

    t = np.arange(5, dtype=float)
    with pytest.raises(ValueError, match="finite"):
        first_discontinuity_time(t, _flat_q(), NAMES, jump_rad=jump_rad)


@pytest.mark.parametrize(
    "clock",
    [
        [0.0, float("nan"), 2.0, 3.0, 4.0],
        [0.0, 1.0, float("inf"), 3.0, 4.0],
    ],
)
def test_first_discontinuity_rejects_nonfinite_clock(clock: list[float]) -> None:
    import numpy as np

    with pytest.raises(ValueError, match="finite"):
        first_discontinuity_time(np.asarray(clock, dtype=float), _flat_q(), NAMES)


@pytest.mark.parametrize("bad_margin", [True, "0.0"])
def test_advance_patch_state_rejects_bool_or_text_margin(bad_margin: object) -> None:
    with pytest.raises(ValueError, match="finite"):
        advance_patch_state(
            _PatchRuntime(),
            bad_margin,  # type: ignore[arg-type]
            dt_s=0.002,
            thresholds=THRESHOLDS,
        )


@pytest.mark.parametrize("bad_dt", [True, "0.002"])
def test_advance_patch_state_rejects_bool_or_text_dt(bad_dt: object) -> None:
    with pytest.raises(ValueError, match="finite"):
        advance_patch_state(_PatchRuntime(), 0.0, dt_s=bad_dt, thresholds=THRESHOLDS)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_threshold", [True, "0.35"])
def test_detect_ik_outliers_rejects_bool_or_text_threshold(
    bad_threshold: object,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        detect_ik_outliers(_flat_q(), NAMES, threshold_rad=bad_threshold)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_jump", [True, "0.5"])
def test_first_discontinuity_rejects_bool_or_text_jump(bad_jump: object) -> None:
    import numpy as np

    t = np.arange(5, dtype=float)
    with pytest.raises(ValueError, match="finite"):
        first_discontinuity_time(t, _flat_q(), NAMES, jump_rad=bad_jump)  # type: ignore[arg-type]
