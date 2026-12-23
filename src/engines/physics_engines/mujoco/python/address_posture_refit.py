"""Address refit held to the posture bands, the grip and still feet (#15277).

:func:`skinned_arm_refit.refit_arms_to_club` pulls trunk coordinates toward a
posture but promises nothing about where they end. :func:`refit_address_posture`
runs it with the targets and weight of ``golf_address_posture.json``, reads the
lumbar and thoracic flexion before and after, and refuses a result outside the
bands, with an open grip, or with a moved foot.

Kinematics only: a pose inside the bands is not shown to be balanced or
dynamically consistent.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python.address_posture_settings import (
    address_posture_readout,
    load_address_posture_settings,
    posture_targets_rad,
)
from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
    ArmRefit,
    RefitOptions,
    body_positions_m,
    refit_arms_to_club,
)
from src.engines.physics_engines.mujoco.python.skinned_swing_refit import (
    WRIST_ANCHOR_TOL_M,
)
from src.shared.python.core.contracts.exceptions import PostconditionError

PostureReadout = Mapping[str, Mapping[str, float | bool]]

#: Bodies whose origins stand for the feet: both heels and both toes.
FOOT_BODIES = ("calcn_r", "toes_r", "calcn_l", "toes_l")


@dataclass(frozen=True)
class AddressPostureRefit:
    """The refitted address with its posture read-outs and foot displacement.

    ``before`` and ``after`` are :func:`address_posture_readout` rows (deg) of
    the pose handed in and of ``refit.q``.
    """

    refit: ArmRefit
    before: PostureReadout
    after: PostureReadout
    foot_shift_m: float


def refit_address_posture(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q: NDArray[np.float64],
    settings_path: Path | None = None,
) -> AddressPostureRefit:
    """Refit address ``q`` with a neutral lower back and the bend in the thorax.

    Preconditions: those of :func:`refit_arms_to_club` and of the settings
    loader (``ValueError``). Postconditions (``PostconditionError``): every
    posture joint is inside its band, the grip is closed within
    ``WRIST_ANCHOR_TOL_M`` and no foot body moved past ``max_foot_shift_m``.
    """
    settings = load_address_posture_settings(settings_path)
    options = RefitOptions(
        posture=posture_targets_rad(settings_path),
        posture_weight=settings["posture_weight"],
    )
    refit = refit_arms_to_club(spec_from, spec_to, q, options)
    feet_before = body_positions_m(spec_from, q, FOOT_BODIES)
    feet_after = body_positions_m(spec_to, refit.q, FOOT_BODIES)
    order = spec_to["coordinate_order"]
    result = AddressPostureRefit(
        refit=refit,
        before=address_posture_readout(q, order, settings_path),
        after=address_posture_readout(refit.q, order, settings_path),
        foot_shift_m=float(np.max(np.linalg.norm(feet_after - feet_before, axis=1))),
    )
    _require_held(result, settings["max_foot_shift_m"])
    return result


def _require_held(result: AddressPostureRefit, max_foot_shift_m: float) -> None:
    """Raise ``PostconditionError`` naming every limit the refit broke."""
    broken = [
        f"{name} at {row['angle_deg']:.2f} deg is outside "
        f"{row['target_deg']} +/- {row['band_deg']} deg"
        for name, row in result.after.items()
        if not row["in_band"]
    ]
    closure = result.refit.closure_m
    if closure > WRIST_ANCHOR_TOL_M:
        broken.append(f"grip open by {closure:.2e} m (limit {WRIST_ANCHOR_TOL_M})")
    if result.foot_shift_m > max_foot_shift_m:
        broken.append(
            f"feet moved {result.foot_shift_m:.2e} m (limit {max_foot_shift_m})"
        )
    if broken:
        raise PostconditionError("; ".join(broken), "refit_address_posture")
