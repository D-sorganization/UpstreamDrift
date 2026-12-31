"""Effect of the bent shaft on the delivery and the ball flight (#15443, child 8).

One MuJoCo rollout of a chain-shaft model is read twice at the same instant:
as rolled out (``bent``), and with the chain coordinates and their rates set to
zero (``straight``), i.e. the club a rigid shaft would present for the same
grip motion. Both deliveries go through the same extractor and the same impact
and flight models, so ``delta = bent - straight`` is due to the shaft alone.

Limits: this is a kinematic comparison, not a second simulation. The grip
motion is not re-solved for a rigid shaft and the impact instant is not
re-timed. Both strikes are taken at the face centre, so the change of strike
point caused by the bend is not included.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.contracts import ensure

from .adapters import NATIVE_CLUB_FACE, ClubFaceSpec, clubhead_series_from_mujoco
from .club_impact import club_impact_for
from .conditions import Rollout
from .extract import extract_impact_parameters
from .flight_report import flight_for_impact
from .target_frame import TargetFrame

Metrics = dict[str, float | None]

_DELIVERY = (
    "clubhead_speed_mps",
    "attack_angle_deg",
    "club_path_deg",
    "face_angle_deg",
    "dynamic_loft_deg",
    "spin_loft_deg",
)
_FLIGHT = ("ball_speed_mph", "launch_deg", "spin_rpm", "carry_m", "lateral_m")


@dataclass(frozen=True)
class ShaftDeliveryEffect:
    """Delivery and flight of the bent and the straightened shaft.

    The names and signs are those of ``ImpactParameters`` and
    ``FlightSummary``. ``delta`` is ``bent - straight``, ``None`` where either
    side is ``None``. A flight outside the model's validity has ``None``
    metrics and its reason in ``flight_unavailable["bent" | "straight"]``.
    """

    bent: Metrics
    straight: Metrics
    delta: Metrics
    flight_unavailable: dict[str, str]

    def to_record(self) -> dict[str, Any]:
        """JSON-friendly copy of the comparison."""
        return {name: dict(value) for name, value in self.__dict__.items()}


def _chain_joints(model: Any, chain_dofs: Sequence[int]) -> tuple[Any, Any]:
    """``(qpos, dof)`` addresses of the chain's 1-DOF joints.

    Checked with ``raise``, as a wrong address would silently straighten a body
    joint and report its motion as shaft bend.
    """
    import mujoco

    dofs = np.asarray(chain_dofs)
    if dofs.ndim != 1 or dofs.size == 0 or dofs.dtype.kind not in "iu":
        raise ValueError(f"chain_dofs must be a list of integers, got {chain_dofs!r}")
    if dofs.min() < 0 or dofs.max() >= model.nv:
        raise ValueError(f"chain_dofs must lie in [0, {model.nv}), got {chain_dofs!r}")
    joints = np.asarray(model.dof_jntid)[dofs]
    one_dof = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    if not np.isin(np.asarray(model.jnt_type)[joints], one_dof).all():
        raise ValueError("chain_dofs must belong to hinge or slide joints")
    return np.asarray(model.jnt_qposadr)[joints], dofs


def shaft_delivery_effect(
    model: Any,
    rollout: Rollout,
    *,
    body_name: str,
    chain_dofs: Sequence[int],
    impact_index: int,
    frame: TargetFrame,
    spec: ClubFaceSpec = NATIVE_CLUB_FACE,
    club: str | None = None,
) -> ShaftDeliveryEffect:
    """Delivery and flight change caused by the shaft bend at ``impact_index``.

    ``chain_dofs`` are the dof indices of the chain shaft's joints, ``body_name``
    the body carrying the head and ``spec`` its face geometry. ``club`` selects
    the head mass, inertia, COR and spin envelope (``None``: driver defaults).

    Preconditions (``ValueError``): the dofs are in range and belong to 1-DOF
    joints, ``impact_index`` is a sample of the rollout, and the head moves at
    impact with either shaft. ``rollout`` is not modified. Postcondition: the
    bent and straight records hold the same metrics.
    """
    q_adr, dofs = _chain_joints(model, chain_dofs)
    straight_q = np.array(rollout.qpos, dtype=float)
    straight_v = np.array(rollout.qvel, dtype=float)
    if not 0 <= impact_index < len(straight_q):
        raise ValueError(f"impact_index {impact_index} not in 0..{len(straight_q) - 1}")
    straight_q[:, q_adr], straight_v[:, dofs] = 0.0, 0.0
    club_impact = None if club is None else club_impact_for(club)
    unavailable: dict[str, str] = {}

    def metrics(side: str, qpos: object, qvel: object) -> Metrics:
        """Delivery and flight metrics of one shaft state."""
        series = clubhead_series_from_mujoco(
            model, rollout.times_s, qpos, qvel, body_name, spec
        )
        delivery = extract_impact_parameters(
            series, frame, impact_index=impact_index, use_tools=False
        )
        flight = flight_for_impact(series, impact_index, frame, club, club_impact)
        if not flight.valid:
            unavailable[side] = flight.invalid_reason
        return {
            **{name: getattr(delivery, name) for name in _DELIVERY},
            **{n: getattr(flight, n) if flight.valid else None for n in _FLIGHT},
        }

    bent = metrics("bent", rollout.qpos, rollout.qvel)
    straight = metrics("straight", straight_q, straight_v)
    ensure(bent.keys() == straight.keys(), "both shafts must report the same metrics")
    delta: Metrics = {}
    for name, value in bent.items():
        reference = straight[name]
        delta[name] = None if value is None or reference is None else value - reference
    return ShaftDeliveryEffect(bent, straight, delta, unavailable)
