"""Peak angular-speed composition across three Schema A records (#16735).

The distal absolute rate is the proximal absolute rate plus the joint's relative
rate, so ``|w_dist(t)| <= |w_prox(t)| + |w_rel(t)|`` at every instant. Peaks give
only the upper bound ``P_dist <= P_prox + P_rel``; the lower bound
``|P_prox - P_rel| <= P_dist`` holds only when the three peaks share one instant.
"""

from __future__ import annotations

import pytest

from src.shared.python.biomechanics.two_schema_reporting import (
    ANGULAR_SPEED_SCHEMA_ID,
    TwoSchemaContractError,
)
from src.shared.python.biomechanics.two_schema_composition import (
    verify_angular_speed_composition,
)

pytestmark = pytest.mark.unit


def _rec(
    segment: str, rate_kind: str, value: float, time_s: float, **kw: object
) -> dict:
    base: dict[str, object] = {
        "schema_id": ANGULAR_SPEED_SCHEMA_ID,
        "schema_version": "1.0.0",
        "segment": segment,
        "rate_kind": rate_kind,
        "quantity": "norm",
        "frame": "z_up_rh",
        "axis": None,
        "peak_value_rad_s": value,
        "peak_time_s": time_s,
        "time_origin": "impact_s_0",
        "filtering": "none_declared",
    }
    base.update(kw)
    return base


def _triple(
    distal: float = 12.0, prox: float = 10.0, rel: float = 4.0, times=(-0.06,) * 3
):
    return (
        _rec("arm", "absolute", distal, times[0]),
        _rec("thorax", "absolute", prox, times[1]),
        _rec("shoulder", "relative", rel, times[2]),
    )


def test_consistent_peaks_return_the_window_and_slack() -> None:
    result = verify_angular_speed_composition(*_triple())
    assert result["upper_bound_rad_s"] == pytest.approx(14.0)
    assert result["lower_bound_rad_s"] == pytest.approx(6.0)
    assert result["lower_bound_checked"] is True
    assert result["upper_slack_rad_s"] == pytest.approx(2.0)


def test_distal_peak_above_the_sum_is_rejected() -> None:
    with pytest.raises(TwoSchemaContractError, match="upper"):
        verify_angular_speed_composition(*_triple(distal=14.5))


def test_lower_bound_is_enforced_only_when_the_peaks_are_simultaneous() -> None:
    low = _triple(distal=3.0)  # below |10 - 4| = 6 at one shared instant
    with pytest.raises(TwoSchemaContractError, match="lower"):
        verify_angular_speed_composition(*low)
    apart = _triple(distal=3.0, times=(-0.06, -0.02, -0.04))
    result = verify_angular_speed_composition(*apart)
    assert result["lower_bound_checked"] is False


def test_a_peak_exactly_on_the_bound_passes_within_atol() -> None:
    assert (
        verify_angular_speed_composition(*_triple(distal=14.0))["upper_slack_rad_s"]
        == 0.0
    )
    with pytest.raises(TwoSchemaContractError):
        verify_angular_speed_composition(*_triple(distal=14.0 + 1e-6), atol=0.0)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d, p, r: (d, p, {**r, "rate_kind": "absolute"}),
        lambda d, p, r: ({**d, "rate_kind": "relative"}, p, r),
        lambda d, p, r: (d, {**p, "rate_kind": "relative"}, r),
        lambda d, p, r: ({**d, "quantity": "signed_component", "axis": "x"}, p, r),
        lambda d, p, r: (d, p, {**r, "time_origin": "top_of_backswing_s_0"}),
        lambda d, p, r: (d, {**p, "filtering": "butterworth_4th_20hz"}, r),
        lambda d, p, r: (d, {**p, "segment": "arm"}, r),
        lambda d, p, r: (d, p, {**r, "segment": "arm"}),
        lambda d, p, r: ({**d, "peak_value_rad_s": float("nan")}, p, r),
        lambda d, p, r: ({**d, "peak_value_rad_s": True}, p, r),
        lambda d, p, r: ({**d, "schema_version": "9.9.9"}, p, r),
    ],
)
def test_mismatched_or_malformed_records_fail_closed(mutate) -> None:
    with pytest.raises(TwoSchemaContractError):
        verify_angular_speed_composition(*mutate(*_triple()))


def test_frame_label_may_differ_because_norms_are_frame_invariant() -> None:
    d, p, r = _triple()
    result = verify_angular_speed_composition(d, p, {**r, "frame": "segment_local_rh"})
    assert result["upper_bound_rad_s"] == pytest.approx(14.0)


@pytest.mark.parametrize("atol", [-1.0, float("nan"), float("inf"), True, "x"])
def test_atol_is_validated(atol: object) -> None:
    with pytest.raises(TwoSchemaContractError):
        verify_angular_speed_composition(*_triple(), atol=atol)  # type: ignore[arg-type]
