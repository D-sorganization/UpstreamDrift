"""Angular-speed composition check over three Schema A records (#16735).

The distal absolute rate is the proximal absolute rate plus the joint's relative
rate, so at every instant ``|w_dist| <= |w_prox| + |w_rel|``. For *peaks* that gives
only the upper bound ``P_dist <= P_prox + P_rel``; the lower bound
``|P_prox - P_rel| <= P_dist`` needs the three values at one instant, so it is
enforced only when the three ``peak_time_s`` agree within ``peak_time_tol_s``.
Norms are frame-invariant, so the ``frame`` labels may differ; the time origin and
filtering conventions must not, or the peaks are not comparable. Guards are
``if ...: raise`` (never ``assert``), so ``python -O`` cannot elide them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .two_schema_reporting import (
    ANGULAR_SPEED_SCHEMA_ID,
    NORM_ATOL_RAD_S,
    TwoSchemaContractError,
    _scalar,
    absolute_norm_bounds,
    validate_record,
)

__all__ = ["PEAK_TIME_TOL_S", "verify_angular_speed_composition"]

PEAK_TIME_TOL_S = 0.0
_SHARED_CONVENTIONS = ("time_origin", "filtering")


def _norm_record(
    record: Mapping[str, object], role: str, rate_kind: str
) -> dict[str, Any]:
    """Validate one record and require it to be a norm of the expected ``rate_kind``."""
    canonical = validate_record(ANGULAR_SPEED_SCHEMA_ID, record)
    if canonical["quantity"] != "norm" or canonical["rate_kind"] != rate_kind:
        raise TwoSchemaContractError(
            f"{role}: needs quantity 'norm' and rate_kind {rate_kind!r}, got "
            f"{canonical['quantity']!r} / {canonical['rate_kind']!r}"
        )
    return canonical


def verify_angular_speed_composition(
    distal_absolute: Mapping[str, object],
    proximal_absolute: Mapping[str, object],
    joint_relative: Mapping[str, object],
    *,
    atol: float = NORM_ATOL_RAD_S,
    peak_time_tol_s: float = PEAK_TIME_TOL_S,
) -> dict[str, Any]:
    """Return the bound window and slack for one distal/proximal/joint peak triple.

    Preconditions: three Schema A ``norm`` records (absolute distal, absolute
    proximal, relative joint) of three distinct segments with equal
    ``time_origin`` and ``filtering``; ``atol`` and ``peak_time_tol_s`` finite
    and ``>= 0`` (bool rejected). Postcondition: the distal peak is at most
    ``P_prox + P_rel + atol``, and at least ``|P_prox - P_rel| - atol`` when the
    peaks are simultaneous; otherwise :class:`TwoSchemaContractError`.
    """
    tolerance = _scalar(atol, "atol", non_negative=True)
    time_tol = _scalar(peak_time_tol_s, "peak_time_tol_s", non_negative=True)
    distal = _norm_record(distal_absolute, "distal_absolute", "absolute")
    proximal = _norm_record(proximal_absolute, "proximal_absolute", "absolute")
    joint = _norm_record(joint_relative, "joint_relative", "relative")
    segments = {distal["segment"], proximal["segment"], joint["segment"]}
    if len(segments) != 3:
        raise TwoSchemaContractError(
            f"three distinct segments required, got {sorted(segments)}"
        )
    for field in _SHARED_CONVENTIONS:
        values = {distal[field], proximal[field], joint[field]}
        if len(values) != 1:
            raise TwoSchemaContractError(
                f"{field} differs across the records: {sorted(values)}"
            )
    peak = distal["peak_value_rad_s"]
    lower, upper = absolute_norm_bounds(
        proximal["peak_value_rad_s"], joint["peak_value_rad_s"]
    )
    if peak > upper + tolerance:
        raise TwoSchemaContractError(
            f"distal peak {peak!r} rad/s exceeds the upper bound {upper!r} rad/s"
        )
    times = [distal["peak_time_s"], proximal["peak_time_s"], joint["peak_time_s"]]
    simultaneous = max(times) - min(times) <= time_tol
    if simultaneous and peak < lower - tolerance:
        raise TwoSchemaContractError(
            f"distal peak {peak!r} rad/s is below the lower bound {lower!r} rad/s "
            "at a shared peak instant"
        )
    return {
        "lower_bound_rad_s": lower,
        "upper_bound_rad_s": upper,
        "lower_bound_checked": simultaneous,
        "upper_slack_rad_s": upper - peak,
    }
