"""SHOW-C1 (#14557 via epic #14556): ImpactTarget pre-coercion DbC hygiene.

Bool / np.bool_ / str / None / oversized-int measured and target values must
fail closed (PreconditionError) instead of being silently coerced
(``True`` -> 1.0) or leaking a bare ``TypeError`` from ``math.isfinite``.
Also holds under ``python -O`` (explicit raises, no ``assert``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.impact_optimization.impact_target import (
    ImpactTarget,
    ImpactWeights,
)

pytestmark = pytest.mark.unit

BAD_VALUES = [True, np.bool_(True), "1.0", None, object(), 1 + 2j, 10**400]


@dataclass(frozen=True)
class _Measured:
    face_deg: float | None
    path_deg: float | None
    aoa_deg: float
    speed_mph: float
    strike_offset_x_m: float | None = 0.0
    strike_offset_y_m: float | None = 0.0


def _cond(**kw):
    base = {
        "face_deg": 0.0,
        "path_deg": 0.0,
        "aoa_deg": 0.0,
        "speed_mph": 100.0,
        "strike_offset_x_m": 0.0,
        "strike_offset_y_m": 0.0,
    }
    base.update(kw)
    return _Measured(**base)


@pytest.mark.parametrize("bad", BAD_VALUES)
def test_weights_reject_bool_str_none_and_overflow(bad) -> None:
    with pytest.raises(PreconditionError):
        ImpactWeights(face=bad)


@pytest.mark.parametrize("bad", BAD_VALUES)
def test_target_rejects_bool_str_none_and_overflow(bad) -> None:
    with pytest.raises(PreconditionError):
        ImpactTarget(face_deg=bad)
    with pytest.raises(PreconditionError):
        ImpactTarget(strike_scale_m=bad)


@pytest.mark.parametrize(
    "bad", [True, np.bool_(True), "125", 10**400, math.nan, math.inf]
)
def test_target_speed_rejects_bad_types_and_nonfinite(bad) -> None:
    with pytest.raises(PreconditionError):
        ImpactTarget(speed_mph=bad)


def test_target_rejects_non_weights_object() -> None:
    with pytest.raises(PreconditionError):
        ImpactTarget(weights="default")  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["face_deg", "path_deg", "aoa_deg", "speed_mph"])
@pytest.mark.parametrize(
    "bad", [True, np.bool_(False), "0.0", math.nan, math.inf, 10**400]
)
def test_deviation_rejects_forged_measured_values(field, bad) -> None:
    with pytest.raises(PreconditionError):
        ImpactTarget(speed_mph=125.0).deviation(_cond(**{field: bad}))


@pytest.mark.parametrize("bad", [True, "0.01", math.nan])
def test_deviation_rejects_forged_strike_values(bad) -> None:
    with pytest.raises(PreconditionError):
        ImpactTarget().deviation(_cond(strike_offset_x_m=bad))


def test_int_and_numpy_scalars_normalize_to_float() -> None:
    t = ImpactTarget(face_deg=1, speed_mph=np.float64(125.0))
    assert t.face_deg == 1.0 and isinstance(t.face_deg, float)
    assert t.speed_mph == 125.0 and isinstance(t.speed_mph, float)
    w = ImpactWeights(face=20)
    assert w.face == 20.0 and isinstance(w.face, float)


def test_deviation_recomputed_independently_with_relative_tolerance() -> None:
    target = ImpactTarget(speed_mph=125.0)
    got = target.deviation(_cond(face_deg=2.0, path_deg=-1.0, speed_mph=120.0))
    expected = 10.0 * 2.0**2 + 1.0 * 1.0**2 + 1.0 * (120.0 - 125.0) ** 2
    assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=0.0)
