"""C2 hitting-zone forearm rotation with a fixed impact angle (#17882)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .operator_phase import Array, SwingPhases, finite_array, ramp


def default_hitting_zone(phases: SwingPhases) -> tuple[float, float]:
    """Last third before and first third after impact on the phase grid."""
    top, hit = phases.phase[phases.top], phases.phase[phases.impact]
    return hit - (hit - top) / 3, hit + (1 - hit) / 3


def apply_face_rotation(
    phases: SwingPhases,
    forearm_rad: ArrayLike,
    *,
    face_rotation_scale: float,
    hitting_zone: tuple[float, float] | None = None,
) -> Array:
    """Scale axial angular velocity inside a phase interval around impact.

    Supply a continuous, unwrapped forearm angle. By default use the last
    third of the downswing and the first third of the follow-through. If
    impact ends the recording, the zone ends there too. The downstream
    flexible-shaft solve must independently check delivered face orientation.
    """
    t = phases.phase
    angle = finite_array(forearm_rad, t.shape)
    scale = float(finite_array(face_rotation_scale, ()))
    if scale <= 0:
        raise ValueError("Expected a positive face rotation scale")

    top, hit = t[phases.top], t[phases.impact]
    if hitting_zone is None:
        start, end = default_hitting_zone(phases)
    else:
        start, end = finite_array(hitting_zone, (2,))
    if not (top < start < hit and (hit < end < 1 or hit == end == 1)):
        raise ValueError("The hitting zone must surround impact with room to blend")

    result = angle.copy()
    if scale == 1:
        return result
    weight = ramp(t, top, start)
    if hit < 1:
        weight *= ramp(1 - t, 0, 1 - end)
    # Integrate the rate change from the impact anchor in closed form.
    # Only taper outside the hitting zone, where compensating rates are needed.
    active = (weight > 0) & (t != hit)
    result[active] += (
        (scale - 1) * weight[active] * (angle[active] - angle[phases.impact])
    )
    if not np.isfinite(result).all():
        raise ValueError("Face rotation produced a non-finite angle")
    return result
