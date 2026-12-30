"""WP2 assembled-club DTO consumed by the WP3 shaft discretizer (#18002).

WP3 spec assumes this flat DTO on ``main``; it is absent (unmerged WP2 uses
a nested ``club_fitting`` shape), so this plain frozen DTO makes the slice
self-contained. Physics validation lives in ``shaft_discretizer`` (DbC).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AssembledClub:
    """Trimmed shaft station grid plus whole-club mass properties (SI).

    ``s_m`` is strictly increasing from 0 (butt) to ``trimmed_length_m``
    (tip); ``ei_nm2``, ``gj_nm2`` and ``rho_lin_kg_m`` are sampled on the
    same grid and treated as piecewise-linear between stations.
    """

    build_id: str
    trimmed_length_m: float
    s_m: np.ndarray
    ei_nm2: np.ndarray
    gj_nm2: np.ndarray
    rho_lin_kg_m: np.ndarray
    shaft_mass_kg: float
    total_mass_kg: float
    balance_point_m: float
    moi_butt_kg_m2: float
    moi_head_butt_kg_m2: float
