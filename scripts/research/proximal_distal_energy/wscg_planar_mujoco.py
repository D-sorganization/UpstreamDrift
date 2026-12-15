"""License-free planar MuJoCo port of the WSCG ZTCF/ZVCF presentation model.

Slice 1 of #16721 (tracked by #16731): the planar two-hand linked system
with the BASE/ZTCF/ZVCF/DELTA counterfactuals, ported from the archived
MATLAB ``2D_Golf_Model`` presentation model to MuJoCo with zero MATLAB
runtime.  The model lives in the world x-z plane (y is the out-of-plane
axis, identically zero), is driven by joint motors on the hand/club
planar joints, and carries a flexible shaft (a passive hinge with
stiffness and damping) between grip and clubhead.

Hand-on-club forces are read from the two grip ``connect`` equality
multipliers (``efc_force``).  ``hand_loads`` guards that reading with a
Design-by-Contract closure check against MuJoCo's own
``qfrc_constraint``: the generalized constraint force reconstructed from
the two hand forces through the grip-site Jacobians must reproduce
``data.qfrc_constraint``.

Counterfactuals are evaluated pointwise at one configuration ``q``:

- BASE: ``(q, qd, u)`` with gravity and passive terms active.
- ZTCF: ``(q, qd, 0)`` -- zero torque, same velocity.
- ZVCF: the engine evaluates ``(q, 0, u)`` with gravity and passive
  terms disabled through ``mjDSBL_GRAVITY | mjDSBL_PASSIVE``.  It is
  never computed as ``BASE - ZTCF`` in code, so the table cannot be
  tautological.
- DELTA: ``BASE - ZTCF`` by definition (force columns only).

Frame and units are declared on every row (``FRAME`` / ``UNITS``) rather
than inherited from the archived MATLAB tables.  Force column names keep
the archived WSCG naming (``lead_force_global_*_n`` etc.); the planar
model emits the y components as exact zeros.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from src.shared.python.core.constants import GRAVITY_M_S2
from src.shared.python.core.contracts.primitives import ensure, require

FRAME = "world_xz_plane (x horizontal, z up, y out-of-plane)"
UNITS: dict[str, str] = {
    "position": "m",
    "force": "n",
    "couple": "nm",
    "speed": "m_s",
    "time": "s",
}
#: Archived WSCG column names used for the planar force/couple table.
TABLE_COLUMNS: tuple[str, ...] = (
    "time_s",
    "lead_position_x_m",
    "lead_position_y_m",
    "lead_position_z_m",
    "trail_position_x_m",
    "trail_position_y_m",
    "trail_position_z_m",
    "midpoint_position_x_m",
    "midpoint_position_y_m",
    "midpoint_position_z_m",
    "lead_force_global_x_n",
    "lead_force_global_y_n",
    "lead_force_global_z_n",
    "trail_force_global_x_n",
    "trail_force_global_y_n",
    "trail_force_global_z_n",
    "resultant_force_global_source_x_n",
    "resultant_force_global_source_y_n",
    "resultant_force_global_source_z_n",
    "equivalent_midpoint_couple_global_source_x_nm",
    "equivalent_midpoint_couple_global_source_y_nm",
    "equivalent_midpoint_couple_global_source_z_nm",
    "clubhead_speed_m_s",
)

GRAVITY_N = float(GRAVITY_M_S2)
LEAD_EQUALITY = 0
TRAIL_EQUALITY = 1
_EQUALITY_NAMES = ("lead_connect", "trail_connect")
_HAND_SITE_NAMES = ("lead_hand_site", "trail_hand_site")
_GRIP_SITE_NAMES = ("lead_grip_site", "trail_grip_site")


@dataclass(frozen=True)
class PlanarMujocoParams:
    """Physical parameters for the planar two-hand MuJoCo model (DbC-guarded)."""

    grip_span_m: float = 0.08
    shaft_length_m: float = 0.85
    hand_mass_kg: float = 0.45
    club_grip_mass_kg: float = 0.15
    shaft_mass_kg: float = 0.12
    head_mass_kg: float = 0.20
    shaft_stiffness_nm_rad: float = 120.0
    shaft_damping_nm_s_rad: float = 0.8
    joint_damping: float = 0.08
    club_angle_rad: float = 0.5
    drive_force_n: float = 12.0
    timestep_s: float = 0.001

    def __post_init__(self) -> None:
        positive = {
            "grip_span_m": self.grip_span_m,
            "shaft_length_m": self.shaft_length_m,
            "hand_mass_kg": self.hand_mass_kg,
            "club_grip_mass_kg": self.club_grip_mass_kg,
            "shaft_mass_kg": self.shaft_mass_kg,
            "head_mass_kg": self.head_mass_kg,
            "timestep_s": self.timestep_s,
        }
        for name, value in positive.items():
            require(
                np.isfinite(value) and value > 0.0,
                f"{name} must be finite and positive",
            )
        require(
            self.shaft_stiffness_nm_rad >= 0.0
            and np.isfinite(self.shaft_stiffness_nm_rad),
            "shaft_stiffness_nm_rad must be finite and non-negative",
        )
        require(
            self.shaft_damping_nm_s_rad >= 0.0
            and np.isfinite(self.shaft_damping_nm_s_rad),
            "shaft_damping_nm_s_rad must be finite and non-negative",
        )
        require(
            self.joint_damping >= 0.0 and np.isfinite(self.joint_damping),
            "joint_damping must be finite and non-negative",
        )
        require(np.isfinite(self.club_angle_rad), "club_angle_rad must be finite")
        require(np.isfinite(self.drive_force_n), "drive_force_n must be finite")
        require(
            self.shaft_length_m > self.grip_span_m,
            "shaft_length_m must exceed grip_span_m",
        )


@dataclass(frozen=True)
class HandLoads:
    """One planar hand-load row with declared frame and units."""

    time_s: float
    lead_position_m: np.ndarray
    trail_position_m: np.ndarray
    lead_force_n: np.ndarray
    trail_force_n: np.ndarray
    midpoint_couple_nm: np.ndarray
    clubhead_speed_m_s: float
    frame: str = FRAME
    units: dict[str, str] = field(default_factory=lambda: dict(UNITS))

    @property
    def midpoint_position_m(self) -> np.ndarray:
        return 0.5 * (self.lead_position_m + self.trail_position_m)

    @property
    def resultant_force_n(self) -> np.ndarray:
        return self.lead_force_n + self.trail_force_n


def resolve_zvcf_disable_flags(disable_enum: Any = None) -> int:
    """Return the disable mask (gravity + passive) for ZVCF evaluation.

    Version-safe across both MuJoCo enum generations: newer bindings
    expose ``mjtDisableBit`` with ``mjDSBL_*`` members, older bindings
    expose ``mjtDisable`` (also ``mjDSBL_*``); bare ``GRAVITY`` /
    ``PASSIVE`` member names are accepted as well.
    """
    enum_cls = disable_enum
    if enum_cls is None:
        enum_cls = getattr(mujoco, "mjtDisableBit", None) or getattr(
            mujoco, "mjtDisable", None
        )
    require(enum_cls is not None, "no MuJoCo disable-bit enum available")

    def _lookup(*names: str) -> Any:
        for name in names:
            member = getattr(enum_cls, name, None)
            if member is not None:
                return member
        return None

    gravity = _lookup("mjDSBL_GRAVITY", "GRAVITY")
    passive = _lookup("mjDSBL_PASSIVE", "PASSIVE")
    require(
        gravity is not None and passive is not None,
        "disable enum must provide gravity and passive bits",
    )
    return int(gravity) | int(passive)


def _hand_body_xml(name: str, mass: float, damping: float) -> str:
    return (
        f'<body name="{name}">'
        f'<joint name="{name}_slide_x" type="slide" axis="1 0 0" damping="{damping}"/>'
        f'<joint name="{name}_slide_z" type="slide" axis="0 0 1" damping="{damping}"/>'
        f'<joint name="{name}_hinge" type="hinge" axis="0 1 0" damping="{damping}"/>'
        f'<geom type="sphere" size="0.035" mass="{mass}" '
        f'contype="0" conaffinity="0"/>'
        f"</body>"
    )


def build_model(params: PlanarMujocoParams) -> mujoco.MjModel:
    """Build the planar two-hand flexible-shaft MuJoCo model."""
    require(params is not None, "params must be provided")
    g = GRAVITY_N
    half_span = 0.5 * params.grip_span_m
    shaft_root = -(half_span + 0.02)
    shaft_end = shaft_root - params.shaft_length_m
    damp = params.joint_damping
    xml = f"""<mujoco model="wscg_planar">
  <option gravity="0 0 {-g:.12g}" timestep="{params.timestep_s:.12g}"
          integrator="Euler" solver="Newton" iterations="100" tolerance="1e-12"/>
  <worldbody>
    {_hand_body_xml("hand_lead", params.hand_mass_kg, damp)}
    {_hand_body_xml("hand_trail", params.hand_mass_kg, damp)}
    <body name="club_grip">
      <joint name="club_slide_x" type="slide" axis="1 0 0" damping="{damp}"/>
      <joint name="club_slide_z" type="slide" axis="0 0 1" damping="{damp}"/>
      <joint name="club_hinge" type="hinge" axis="0 1 0" damping="{damp}"/>
      <geom type="capsule" size="0.015" fromto="0 0 {half_span:.12g} 0 0 {-half_span:.12g}"
            mass="{params.club_grip_mass_kg}" contype="0" conaffinity="0"/>
      <site name="lead_grip_site" pos="0 0 {half_span:.12g}" size="0.004"/>
      <site name="trail_grip_site" pos="0 0 {-half_span:.12g}" size="0.004"/>
      <body name="shaft" pos="0 0 {shaft_root:.12g}">
        <joint name="shaft_flex" type="hinge" axis="0 1 0"
               stiffness="{params.shaft_stiffness_nm_rad:.12g}"
               damping="{params.shaft_damping_nm_s_rad:.12g}"/>
        <geom type="capsule" size="0.008" fromto="0 0 0 0 0 {shaft_end - shaft_root:.12g}"
              mass="{params.shaft_mass_kg}" contype="0" conaffinity="0"/>
        <body name="clubhead" pos="0 0 {shaft_end - shaft_root:.12g}">
          <geom type="box" size="0.05 0.012 0.018" pos="0.04 0 0"
                mass="{params.head_mass_kg}" contype="0" conaffinity="0"/>
          <site name="clubhead_site" pos="0.04 0 0" size="0.004"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="lead_slide_x" joint="hand_lead_slide_x"/>
    <motor name="lead_slide_z" joint="hand_lead_slide_z"/>
    <motor name="lead_wrist" joint="hand_lead_hinge"/>
    <motor name="trail_slide_x" joint="hand_trail_slide_x"/>
    <motor name="trail_slide_z" joint="hand_trail_slide_z"/>
    <motor name="trail_wrist" joint="hand_trail_hinge"/>
    <motor name="club_swing" joint="club_hinge"/>
  </actuator>
  <equality>
    <connect name="lead_connect" site1="lead_hand_site" site2="lead_grip_site"
             solref="0.0005 1" solimp="0.9 0.99 0.001"/>
    <connect name="trail_connect" site1="trail_hand_site" site2="trail_grip_site"
             solref="0.0005 1" solimp="0.9 0.99 0.001"/>
  </equality>
</mujoco>"""
    # Hand sites are added onto the hand bodies after assembly so the
    # site names resolve against the hand bodies (origins).
    xml = xml.replace(
        '<body name="hand_lead">',
        '<body name="hand_lead"><site name="lead_hand_site" pos="0 0 0" size="0.004"/>',
    ).replace(
        '<body name="hand_trail">',
        '<body name="hand_trail"><site name="trail_hand_site" pos="0 0 0" size="0.004"/>',
    )
    model = mujoco.MjModel.from_xml_string(xml)
    ensure(model.neq == 2, "model must carry exactly two grip equalities")
    ensure(model.nu == 7, "model must carry seven joint motors")
    ensure(
        np.allclose(model.opt.gravity, [0.0, 0.0, -g]),
        "gravity must be the canonical -z value",
    )
    return model


def _site_id(model: mujoco.MjModel, name: str) -> int:
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    require(site_id >= 0, f"site {name} must exist in model")
    return int(site_id)


def initial_state(
    params: PlanarMujocoParams, model: mujoco.MjModel
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a constraint-consistent (qpos, qvel, ctrl) at the address pose.

    Hand slide coordinates are calibrated so each hand site sits exactly
    on its grip site for the declared club angle.
    """
    require(model.nq == 10, "model must have ten planar coordinates")
    data = mujoco.MjData(model)
    qpos = np.zeros(model.nq)
    # Club hinge is the third club coordinate (slides x, z, hinge).
    club_hinge_q = 8
    qpos[club_hinge_q] = params.club_angle_rad
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    lead_grip = data.site_xpos[_site_id(model, "lead_grip_site")].copy()
    trail_grip = data.site_xpos[_site_id(model, "trail_grip_site")].copy()
    # Hand bodies contribute slide x, slide z, hinge per hand, in order.
    qpos[0], qpos[1] = lead_grip[0], lead_grip[2]
    qpos[3], qpos[4] = trail_grip[0], trail_grip[2]
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    for hand_name, grip_name in zip(_HAND_SITE_NAMES, _GRIP_SITE_NAMES, strict=True):
        separation = np.linalg.norm(
            data.site_xpos[_site_id(model, hand_name)]
            - data.site_xpos[_site_id(model, grip_name)]
        )
        ensure(bool(separation < 1e-9), f"{hand_name} must close on {grip_name}")
    ctrl = np.zeros(model.nu)
    total_mass = (
        2.0 * params.hand_mass_kg
        + params.club_grip_mass_kg
        + params.shaft_mass_kg
        + params.head_mass_kg
    )
    # Slide-z motors hold the hands/club against gravity; x motors drive.
    ctrl[1] = 0.5 * total_mass * GRAVITY_N
    ctrl[4] = 0.5 * total_mass * GRAVITY_N
    ctrl[0] = params.drive_force_n
    ctrl[3] = params.drive_force_n
    ctrl[6] = 2.0
    return qpos, np.zeros(model.nv), ctrl


def _site_jacobian(
    model: mujoco.MjModel, data: mujoco.MjData, site_name: str
) -> np.ndarray:
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, _site_id(model, site_name))
    return jacp


def hand_loads(
    model: mujoco.MjModel, data: mujoco.MjData, time_s: float = 0.0
) -> HandLoads:
    """Read the two hand-on-club forces from the grip equality multipliers.

    The returned forces act on the club at the grip sites (world frame).
    A DbC closure guard reconstructs MuJoCo's generalized constraint
    force from the two hand forces through the site Jacobians and
    requires agreement with ``data.qfrc_constraint``.
    """
    require(model.neq == 2, "model must carry exactly two grip equalities")
    require(data.efc_force is not None, "data must carry constraint rows")
    equality_type = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    forces: list[np.ndarray] = []
    reconstructed = np.zeros(model.nv)
    for eq_id, (hand_site, grip_site) in enumerate(
        zip(_HAND_SITE_NAMES, _GRIP_SITE_NAMES, strict=True)
    ):
        rows = np.flatnonzero(
            (np.asarray(data.efc_type) == equality_type)
            & (np.asarray(data.efc_id) == eq_id)
        )
        require(rows.size == 3, f"equality {_EQUALITY_NAMES[eq_id]} must have 3 rows")
        multiplier = np.asarray(data.efc_force, dtype=float)[rows]
        # efc_force is the generalized-force coefficient: the constraint
        # applies -J^T f, so the force on the grip (club) body is -f
        # along the connect rows and +f on the hand body.
        force_on_club = -multiplier
        forces.append(force_on_club)
        reconstructed += _site_jacobian(model, data, grip_site).T @ force_on_club
        reconstructed += _site_jacobian(model, data, hand_site).T @ (-force_on_club)
    lead_force, trail_force = forces[LEAD_EQUALITY], forces[TRAIL_EQUALITY]
    ensure(
        np.allclose(
            reconstructed, np.asarray(data.qfrc_constraint), atol=1e-5, rtol=1e-5
        ),
        "hand forces must reproduce qfrc_constraint (closure guard)",
    )
    lead_pos = np.asarray(
        data.site_xpos[_site_id(model, "lead_grip_site")], dtype=float
    )
    trail_pos = np.asarray(
        data.site_xpos[_site_id(model, "trail_grip_site")], dtype=float
    )
    midpoint = 0.5 * (lead_pos + trail_pos)
    couple = np.cross(lead_pos - midpoint, lead_force) + np.cross(
        trail_pos - midpoint, trail_force
    )
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(
        model,
        data,
        mujoco.mjtObj.mjOBJ_SITE,
        _site_id(model, "clubhead_site"),
        velocity,
        0,
    )
    speed = float(np.linalg.norm(velocity[:3]))
    row = HandLoads(
        time_s=float(time_s),
        lead_position_m=lead_pos.copy(),
        trail_position_m=trail_pos.copy(),
        lead_force_n=lead_force.copy(),
        trail_force_n=trail_force.copy(),
        midpoint_couple_nm=couple,
        clubhead_speed_m_s=speed,
    )
    ensure(bool(np.all(np.isfinite(row.lead_force_n))), "lead force must be finite")
    ensure(bool(np.all(np.isfinite(row.trail_force_n))), "trail force must be finite")
    ensure(bool(np.isfinite(row.clubhead_speed_m_s)), "clubhead speed must be finite")
    return row


def _loads_at(
    model: mujoco.MjModel,
    scratch: mujoco.MjData,
    qpos: np.ndarray,
    qvel: np.ndarray,
    ctrl: np.ndarray,
    *,
    time_s: float,
    disableflags: int = 0,
) -> HandLoads:
    require(qpos.shape == (model.nq,), "qpos shape must match model")
    require(qvel.shape == (model.nv,), "qvel shape must match model")
    require(ctrl.shape == (model.nu,), "ctrl shape must match model")
    require(bool(np.all(np.isfinite(qpos))), "qpos must be finite")
    require(bool(np.all(np.isfinite(qvel))), "qvel must be finite")
    require(bool(np.all(np.isfinite(ctrl))), "ctrl must be finite")
    saved_flags = int(model.opt.disableflags)
    try:
        model.opt.disableflags = int(disableflags)
        scratch.qpos[:] = qpos
        scratch.qvel[:] = qvel
        scratch.ctrl[:] = ctrl
        mujoco.mj_forward(model, scratch)
        return hand_loads(model, scratch, time_s=time_s)
    finally:
        model.opt.disableflags = saved_flags


def _delta_row(base: HandLoads, ztcf: HandLoads) -> HandLoads:
    return HandLoads(
        time_s=base.time_s,
        lead_position_m=base.lead_position_m,
        trail_position_m=base.trail_position_m,
        lead_force_n=base.lead_force_n - ztcf.lead_force_n,
        trail_force_n=base.trail_force_n - ztcf.trail_force_n,
        midpoint_couple_nm=base.midpoint_couple_nm - ztcf.midpoint_couple_nm,
        clubhead_speed_m_s=base.clubhead_speed_m_s - ztcf.clubhead_speed_m_s,
    )


def evaluate_counterfactuals(
    params: PlanarMujocoParams,
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    ctrl: np.ndarray,
    *,
    time_s: float = 0.0,
) -> dict[str, HandLoads]:
    """Evaluate BASE/ZTCF/ZVCF/DELTA hand loads at one configuration.

    ZVCF is evaluated by the engine at zero velocity with gravity and
    passive terms disabled; it is never formed as ``BASE - ZTCF``.
    """
    require(params is not None, "params must be provided")
    scratch = mujoco.MjData(model)
    zero_ctrl = np.zeros(model.nu)
    zero_vel = np.zeros(model.nv)
    base = _loads_at(model, scratch, qpos, qvel, ctrl, time_s=time_s)
    ztcf = _loads_at(model, scratch, qpos, qvel, zero_ctrl, time_s=time_s)
    zvcf = _loads_at(
        model,
        scratch,
        qpos,
        zero_vel,
        ctrl,
        time_s=time_s,
        disableflags=resolve_zvcf_disable_flags(),
    )
    delta = _delta_row(base, ztcf)
    ensure(
        bool(np.all(np.isfinite(delta.lead_force_n))), "DELTA lead force must be finite"
    )
    ensure(
        bool(np.all(np.isfinite(delta.trail_force_n))),
        "DELTA trail force must be finite",
    )
    return {"BASE": base, "ZTCF": ztcf, "ZVCF": zvcf, "DELTA": delta}


def main() -> None:
    """Print the counterfactual hand-load table at the address pose."""
    params = PlanarMujocoParams()
    model = build_model(params)
    qpos, qvel, ctrl = initial_state(params, model)
    tables = evaluate_counterfactuals(params, model, qpos, qvel, ctrl)
    print("counterfactual,lead_fx_n,lead_fz_n,trail_fx_n,trail_fz_n,clubhead_speed_m_s")
    for name, row in tables.items():
        print(
            f"{name},{row.lead_force_n[0]:.6g},{row.lead_force_n[2]:.6g},"
            f"{row.trail_force_n[0]:.6g},{row.trail_force_n[2]:.6g},"
            f"{row.clubhead_speed_m_s:.6g}"
        )


if __name__ == "__main__":
    main()
