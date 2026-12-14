"""License-free MuJoCo planar WSCG hand loads (Issue #16721, slice 1).

WSCG 2024 ran a planar, joint-torque-driven two-hand swing model with a
flexible-beam shaft in MATLAB/Simscape and presented it as BASE/ZTCF/ZVCF/DELTA
hand-force tables (``WSCG_2024_LEGACY_EVIDENCE_AUDIT.md``, portable cache under
``data/wscg_two_hand_raw/``). This module reproduces that structure in MuJoCo
with no MATLAB dependency: a floating planar club, the trail hand closed by a
weld, the lead hand closed by a point (connect) constraint. The lead hand
transmits force but no couple, so the club couple emerges from two separated
forces -- the mechanism the decks present.

Conventions are declared, not inherited: MuJoCo world frame, SI, x along the
target line, z up, gravity (0, 0, -GRAVITY_M_S2), swing plane x-z with normal
PLANE_NORMAL = +y. Forces are newtons applied *on the club*; the couple is the
moment of those two forces about the grip midpoint, in newton-metres, about +y.
Hand loads are read, not estimated: ``data.efc_J`` reshaped to (nefc, nv) times
``data.efc_force`` gives each equality's generalized constraint force, and for
the club's free joint the translational rows *are* the Cartesian force. That
decomposition is guarded against MuJoCo's own ``qfrc_constraint`` (measured 0.0),
so a wrong row mapping fails at the source instead of reading as a force.
Counterfactuals are pointwise at one state, never a forward-integrated
trajectory, per the canonical definitions (#14494/#14497): ``base`` is (q, v)
with torques u; ``ztcf`` is (q, v) with u = 0, the drift; ``zvcf`` is (q, v = 0)
with torques u, gravity and passive terms off; ``delta`` is base - ztcf, the
archived convention. #14438 verifies base = ztcf + zvcf at the acceleration
level; at the constraint-force level the split is NOT additive on this model --
measured 185 N against a 335 N base peak -- because MuJoCo equality multipliers
are regularization dependent. Additivity is asserted nowhere here, and no
tolerance is tuned to make a non-identity pass.

Scope: criteria 1 and 4 of #16721 plus the convention half of 2; archived-force
parity, the visual QC gate and the forward torque-cut comparison are later slices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from scripts.research.proximal_distal_energy.two_hand_wrench import two_contact_wrench
from src.shared.python.contracts import ensure, require
from src.shared.python.core.constants import GRAVITY_M_S2

#: Planar two-hand WSCG club. ``compiler angle="radian"`` is required: MuJoCo
#: defaults to degrees, which would silently shrink the declared joint ROM.
PLANAR_WSCG_XML = f"""
<mujoco>
<compiler angle="radian"/>
<option timestep="0.002" gravity="0 0 -{float(GRAVITY_M_S2)}" iterations="500" tolerance="1e-12"/>
<default><joint damping="0.05" armature="0.01" limited="true" range="-2.8 2.8"/><geom contype="0" conaffinity="0"/></default>
<worldbody>
<body name="shoulder_frame" pos="0 0 1.45">
  <body name="lead_upper" pos="0 0 0"><joint name="lead_shoulder" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0.012 0 0.36 0.012 0" size="0.025" mass="1.6"/>
    <body name="lead_fore" pos="0.36 0 0"><joint name="lead_elbow" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0.012 0 0.32 0.012 0" size="0.02" mass="1.1"/>
      <body name="lead_hand" pos="0.32 0 0"><geom type="sphere" size="0.03" mass="0.45" pos="0 0.012 0"/><site name="lead_grip" pos="0.04 0 0"/></body>
    </body>
  </body>
  <body name="trail_upper" pos="0 0 0"><joint name="trail_shoulder" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 -0.012 0 0.30 -0.012 0" size="0.025" mass="1.6"/>
    <body name="trail_fore" pos="0.30 0 0"><joint name="trail_elbow" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 -0.012 0 0.30 -0.012 0" size="0.02" mass="1.1"/>
      <body name="trail_hand" pos="0.30 0 0"><geom type="sphere" size="0.03" mass="0.45" pos="0 -0.012 0"/></body>
    </body>
  </body>
</body>
<body name="club_grip" pos="0.62 0 1.45"><freejoint/><geom type="capsule" fromto="0 0 0 0.20 0 0" size="0.016" mass="0.09"/><site name="club_anchor" pos="0.10 0 0"/>
  <body name="shaft_upper" pos="0.20 0 0"><joint name="shaft_1" type="hinge" axis="0 1 0" stiffness="150" damping="0.3"/><geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.014" mass="0.07"/>
    <body name="shaft_tip" pos="0.25 0 0"><joint name="shaft_2" type="hinge" axis="0 1 0" stiffness="150" damping="0.3"/><geom type="capsule" fromto="0 0 0 0.10 0 0" size="0.013" mass="0.06"/>
      <body name="clubhead" pos="0.10 0 0"><geom type="box" size="0.05 0.015 0.02" mass="0.20"/></body>
    </body>
  </body>
</body>
</worldbody>
<equality><weld name="trail_weld" body1="trail_hand" body2="club_grip" solref="0.004 1" solimp="0.99 0.999 1e-6"/><connect name="lead_connect" site1="lead_grip" site2="club_anchor" solref="0.004 1" solimp="0.99 0.999 1e-6"/></equality>
<actuator><motor name="lead_shoulder_motor" joint="lead_shoulder" ctrlrange="-60 60"/><motor name="lead_elbow_motor" joint="lead_elbow" ctrlrange="-60 60"/><motor name="trail_shoulder_motor" joint="trail_shoulder" ctrlrange="-60 60"/><motor name="trail_elbow_motor" joint="trail_elbow" ctrlrange="-60 60"/></actuator>
</mujoco>
"""

CLUB_BODY, LEAD_SITE, CLUB_HEAD = "club_grip", "club_anchor", "clubhead"
LEAD_EQUALITY, TRAIL_EQUALITY = "lead_connect", "trail_weld"  # grip closure

#: Declared swing-plane normal; the presentation couple is taken about it, and
#: the in-plane basis handed to the shared wrench helper is world (x, z).
PLANE_NORMAL = np.array([0.0, 1.0, 0.0])
_AXES = (0, 2)
#: Distance along the club between the lead connect point and the trail weld,
#: and the constraint rows those two equalities contribute (3 connect + 6 weld).
GRIP_SEPARATION_M = 0.10
GRIP_ROWS = 9

#: Deterministic program ctrl_i(t) = AMPLITUDE sin(2 pi FREQ t + i). Measured
#: peak arm angle is 2.2 rad, inside the declared 2.8 rad ROM, so no joint-limit
#: row is engaged and every sample stays a pure two-equality grip closure.
TORQUE_AMPLITUDE_NM = 6.0
TORQUE_FREQUENCY_HZ = 1.3
HORIZON_S = 0.3
SAMPLE_EVERY = 10

MPH_PER_METRE_PER_SECOND = 2.2369362920544
#: Bound on the multiplier decomposition against MuJoCo's qfrc_constraint
#: (measured 0.0 here) and the archived DELTA rule delta = base - ztcf, exact.
CLOSURE_ABS_TOLERANCE_N = 1e-9
DELTA_ABS_TOLERANCE_N = 1e-12

#: Columns the counterfactual split is compared on (engine outputs, so any
#: additivity statement stays a measurement), minus one evaluation diagnostics.
_FORCE_KEYS = tuple(
    f"{hand}_force_global_{axis}_n" for hand in ("lead", "trail") for axis in "xyz"
)
_NOT_DIFFERENCED = ("closure_residual_n",)


def resolve_zvcf_disable_flags(bits: Any) -> int:
    """Gravity|passive disable-bit union for either MuJoCo enum generation.

    MuJoCo <= 3.3 exposes the single PASSIVE umbrella bit and lacks the
    per-term bits; 3.8.0 removes PASSIVE in favour of SPRING, DAMPER and
    FRICTIONLOSS. Each access is guarded so import never evaluates a bit the
    installed enum does not declare.
    """
    flags = int(bits.mjDSBL_GRAVITY)
    if hasattr(bits, "mjDSBL_PASSIVE"):
        return flags | int(bits.mjDSBL_PASSIVE)
    for name in ("mjDSBL_SPRING", "mjDSBL_DAMPER", "mjDSBL_FRICTIONLOSS"):
        flags |= int(getattr(bits, name, 0))
    return flags


_ZVCF_DISABLE_FLAGS = resolve_zvcf_disable_flags(mujoco.mjtDisableBit)

#: Used by the contract test to engage a non-grip constraint row (ROM is 2.8).
LIMITED_COORDINATE = 0
BEYOND_LIMIT_COORDINATE = 3.0


@dataclass(frozen=True)
class HandLoads:
    """The two hand-on-club forces at one state, in the declared world frame."""

    lead_n: np.ndarray
    trail_n: np.ndarray
    lead_point_m: np.ndarray
    trail_point_m: np.ndarray
    closure_residual_n: float

    def __post_init__(self) -> None:
        for name in ("lead_n", "trail_n", "lead_point_m", "trail_point_m"):
            vector = np.asarray(getattr(self, name), dtype=float)
            require(vector.shape == (3,), f"{name} must be a 3-vector")
            require(bool(np.all(np.isfinite(vector))), f"{name} must be finite")
            object.__setattr__(self, name, vector)

    @property
    def resultant_n(self) -> np.ndarray:
        """Net force the two hands apply to the club."""
        return self.lead_n + self.trail_n

    @property
    def out_of_plane_force_n(self) -> float:
        """Largest out-of-plane component; planarity is measured, not assumed."""
        return float(max(abs(self.lead_n[1]), abs(self.trail_n[1])))

    def couple_about_midpoint_nm(self) -> float:
        """Moment of the two hand forces about the grip midpoint, about +y."""
        points = np.vstack((self.lead_point_m, self.trail_point_m))[:, _AXES]
        forces = np.vstack((self.lead_n, self.trail_n))[:, _AXES]
        _resultant, moment = two_contact_wrench(points, forces, points.mean(axis=0))
        # two_contact_wrench measures the moment about e_x x e_z, which is -y.
        return float(-moment)


def build_model() -> mujoco.MjModel:
    """Compile the planar two-hand WSCG club model."""
    model = mujoco.MjModel.from_xml_string(PLANAR_WSCG_XML)
    require(model.nu == 4, "the planar WSCG model has four arm torques")
    require(model.neq == 2, "the grip is closed by exactly two equalities")
    return model


def _id(model: mujoco.MjModel, kind: Any, name: str) -> int:
    identifier = int(mujoco.mj_name2id(model, kind, name))
    require(identifier >= 0, f"the model has no {kind.name} named {name!r}")
    return identifier


def _club_free_dof(model: mujoco.MjModel) -> int:
    """Generalized-coordinate address of the club's free joint."""
    club = _id(model, mujoco.mjtObj.mjOBJ_BODY, CLUB_BODY)
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    for joint in range(model.njnt):
        if int(model.jnt_bodyid[joint]) == club and int(model.jnt_type[joint]) == free:
            return int(model.jnt_dofadr[joint])
    raise ValueError(f"{CLUB_BODY} must carry the club's free joint")


def closure_gap_m(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """World distance between the lead hand grip site and the club anchor."""
    lead = _id(model, mujoco.mjtObj.mjOBJ_SITE, "lead_grip")
    club = _id(model, mujoco.mjtObj.mjOBJ_SITE, LEAD_SITE)
    return data.site_xpos[lead] - data.site_xpos[club]


def grip_points_m(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[np.ndarray, np.ndarray]:
    """Contact points of the lead connect and the trail weld, in world metres."""
    site = _id(model, mujoco.mjtObj.mjOBJ_SITE, LEAD_SITE)
    club = _id(model, mujoco.mjtObj.mjOBJ_BODY, CLUB_BODY)
    return data.site_xpos[site].copy(), data.xpos[club].copy()


def hand_loads(model: mujoco.MjModel, data: mujoco.MjData) -> HandLoads:
    """Extract the two hand-on-club forces at ``data``'s current state.

    ``mj_forward`` runs first so the multipliers match the accelerations.

    Raises:
        ValueError: if a constraint row other than the two grip equalities is
            active, or the multipliers do not reproduce ``qfrc_constraint``.
    """
    mujoco.mj_forward(model, data)
    nefc = int(data.nefc)
    require(
        nefc == GRIP_ROWS,
        f"hand loads support only grip equality rows: {nefc} constraint rows are "
        f"active, expected {GRIP_ROWS} (a joint limit or contact is engaged)",
        value=nefc,
    )
    ids = data.efc_id[:nefc].astype(int)
    lam = data.efc_force[:nefc]
    jacobian = data.efc_J[: nefc * model.nv].reshape(nefc, model.nv)
    dof = _club_free_dof(model)
    forces = {}
    for hand, label in (("lead", LEAD_EQUALITY), ("trail", TRAIL_EQUALITY)):
        rows = ids == _id(model, mujoco.mjtObj.mjOBJ_EQUALITY, label)
        forces[hand] = jacobian[rows].T @ lam[rows]
    lead_n, trail_n = forces["lead"][dof : dof + 3], forces["trail"][dof : dof + 3]
    residual = lead_n + trail_n - data.qfrc_constraint[dof : dof + 3]
    # The guard covers the forces this object publishes, so a sign change in
    # either field cannot hide behind a separately built sum.
    ensure(
        float(np.max(np.abs(residual))) <= CLOSURE_ABS_TOLERANCE_N,
        "the grip multipliers must reproduce MuJoCo's qfrc_constraint on the club",
    )
    return HandLoads(
        lead_n, trail_n, *grip_points_m(model, data), float(np.max(np.abs(residual)))
    )


def _velocity(
    model: mujoco.MjModel, data: mujoco.MjData, name: str, *, site: bool
) -> np.ndarray:
    """Linear velocity of a site or body frame, in metres per second."""
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    kind = mujoco.mjtObj.mjOBJ_SITE if site else mujoco.mjtObj.mjOBJ_BODY
    call = mujoco.mj_jacSite if site else mujoco.mj_jacBody
    call(model, data, jacp, jacr, _id(model, kind, name))
    return jacp @ data.qvel


def _row(
    loads: HandLoads, velocity: dict[str, np.ndarray], u: np.ndarray
) -> dict[str, float]:
    """One table row, in the archived WSCG column naming and declared units."""
    row: dict[str, float] = {}
    stems = (
        ("lead_force_global", loads.lead_n, "n"),
        ("trail_force_global", loads.trail_n, "n"),
        ("resultant_force_global_source", loads.resultant_n, "n"),
        ("lead_position", loads.lead_point_m, "m"),
        ("trail_position", loads.trail_point_m, "m"),
        ("lead_velocity_global", velocity["lead"], "m_s"),
        ("trail_velocity_global", velocity["club"], "m_s"),
    )
    for stem, value, unit in stems:
        for component, axis in zip(value, "xyz", strict=True):
            row[f"{stem}_{axis}_{unit}"] = float(component)
    couple = loads.couple_about_midpoint_nm()
    row["force_moment_midpoint_y_nm"] = couple
    row["equivalent_midpoint_couple_y_nm"] = couple
    row["lead_linear_power_w"] = float(loads.lead_n @ velocity["lead"])
    row["trail_linear_power_w"] = float(loads.trail_n @ velocity["club"])
    speed = float(np.linalg.norm(velocity["head"])) * MPH_PER_METRE_PER_SECOND
    row["clubhead_speed_mph"] = speed
    row["lead_command_torque_nm"] = float(u[1])
    row["trail_command_torque_nm"] = float(u[3])
    row["out_of_plane_force_n"] = loads.out_of_plane_force_n
    row["closure_residual_n"] = loads.closure_residual_n
    return row


def _evaluate(
    model: mujoco.MjModel,
    probe: mujoco.MjData,
    q: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    *,
    zvcf: bool,
) -> dict[str, float]:
    """Counterfactual row for the pointwise state (q, v) under control u."""
    probe.qpos[:], probe.qvel[:], probe.ctrl[:] = q, v, u
    if zvcf:
        model.opt.disableflags |= _ZVCF_DISABLE_FLAGS
    try:
        kinds = ((LEAD_SITE, True), (CLUB_BODY, False), (CLUB_HEAD, False))
        speeds = (
            _velocity(model, probe, name, site=is_site) for name, is_site in kinds
        )
        velocity = dict(zip(("lead", "club", "head"), speeds, strict=True))
        return _row(hand_loads(model, probe), velocity, u)
    finally:
        if zvcf:
            model.opt.disableflags &= ~_ZVCF_DISABLE_FLAGS


def run_cases(
    model: mujoco.MjModel | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Roll the deterministic program and emit the four WSCG case tables.

    Returns ``case -> column -> (samples,)`` mappings, named after the archived
    WSCG table columns.
    """
    compiled = model if model is not None else build_model()
    sim, probe = mujoco.MjData(compiled), mujoco.MjData(compiled)
    names = ("base", "ztcf", "zvcf", "delta")
    rows: dict[str, list[dict[str, float]]] = {name: [] for name in names}
    times: list[float] = []
    for step in range(round(HORIZON_S / compiled.opt.timestep)):
        wave = TORQUE_AMPLITUDE_NM * np.sin(
            2 * np.pi * TORQUE_FREQUENCY_HZ * sim.time + np.arange(compiled.nu)
        )
        sim.ctrl[:] = np.clip(wave, *compiled.actuator_ctrlrange.T)
        if step % SAMPLE_EVERY == SAMPLE_EVERY - 1:
            q, v, u = sim.qpos.copy(), sim.qvel.copy(), sim.ctrl.copy()
            base = _evaluate(compiled, probe, q, v, u, zvcf=False)
            ztcf = _evaluate(compiled, probe, q, v, np.zeros_like(u), zvcf=False)
            zvcf = _evaluate(compiled, probe, q, np.zeros_like(v), u, zvcf=True)
            delta = {k: base[k] - ztcf[k] for k in base if k not in _NOT_DIFFERENCED}
            for name, row in zip(names, (base, ztcf, zvcf, delta), strict=True):
                rows[name].append(row)
            times.append(float(sim.time))
        mujoco.mj_step(compiled, sim)
    require(bool(rows["base"]), "the program sampled no state")
    cases = {
        name: {key: np.array([row[key] for row in collected]) for key in collected[0]}
        for name, collected in rows.items()
    }
    for case in cases.values():
        case["time_s"] = np.asarray(times)
    return cases
