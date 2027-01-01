"""Grip-driven flexible-shaft simulation (club fitting groundwork, #15684).

The club body follows a PRESCRIBED motion of the grip point (cubic spline of
the grip, C2 rotation spline of the orientation) and only the shaft chain
coordinates are integrated, ``M_cc qdd_c = f_c - M_cr a_root``, with
``f = qfrc_passive - qfrc_bias`` (springs, damping, gravity, Coriolis and
centrifugal terms) from MuJoCo. The shaft therefore sees the full inertial
loading of the hand motion, which a mocap-parented chain would not.

This is a SAME-HAND-MOTION study: the golfer does not adapt to the shaft, so
the head-speed change it reports is the kinematic effect of the bend for one
fixed hand path, not a speed-potential model of a player who re-times the
swing for a different shaft.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import numbers
from typing import Any

import numpy as np
from scipy.optimize import root
from scipy.spatial.transform import Rotation

from src.shared.python.club_data.assemble import assemble
from src.shared.python.club_data.shaft_discretizer import discretize_shaft
from src.shared.python.club_fitting.club_build import ClubBuild
from src.shared.python.club_fitting.grip_motion import (
    ClubPoseTrack,
    FittingSettings,
    GripMotion,
    grip_point_in_club,
    load_settings,
    unit_vector,
)
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.motion_matching import club_models as cm
from src.shared.python.motion_matching import club_shaft_chain as cs

logger = logging.getLogger(__name__)

_GRAVITY_VECTOR_M_S2 = (0.0, 0.0, -float(GRAVITY_M_S2))
_UP = np.array([0.0, 0.0, 1.0])
_QUASI_STATIC_ITERATIONS = 200
_QUASI_STATIC_TOL = 1e-12  # rad, fixed-point convergence of the initial bend
#: Largest accepted static bend of one joint, rad. The joint springs are linear in the
#: angle, so a soft joint also balances folded right over: over 2448 starts (driver
#: and 7-iron, Ladies to X-Stiff, 1 to 4 links, stiffness scales 0.3 to 1.0, lead-ins
#: 0.06 to 0.45 s) the iteration ended nine times at 4.6 to 4.9 rad, with 1 link and
#: a load below 1e-12. Every bend followed from the unloaded shaft was below 0.71 rad.
_MAX_STATIC_BEND_RAD = math.pi / 2.0
#: Half-step of the central difference that rates the static bend at the start
#: (#17197). Chosen, not measured: it agrees with a four-times finer step to
#: about 2e-5 relative on a 1 rad/s bend, and a coarser step starts to matter at
#: 5 ms (4e-4). See docs/research/grip_driven_shaft_start_state/.
_STATIC_RATE_STEP_S = 1e-3
_HORIZONTAL_TOL = 1e-6
_TIME_RTOL = 1e-9  # relative float drift of the integrator time grid


@dataclass(frozen=True)
class HeadGeometry:
    """Face centre and unit face normal in the club-body frame."""

    centre_club_m: np.ndarray
    normal_club: np.ndarray

    def __post_init__(self) -> None:
        c = np.asarray(self.centre_club_m, dtype=float)
        if c.shape != (3,) or not np.all(np.isfinite(c)):
            raise ValueError("centre_club_m must be a finite 3-vector")
        object.__setattr__(self, "centre_club_m", c)
        object.__setattr__(
            self, "normal_club", unit_vector("normal_club", self.normal_club)
        )


def _load_tip(doc: dict[str, Any], chain: cs.ShaftChain, build: ClubBuild) -> None:
    """Apply the WP3 terminal load once to a fresh, synthetic clamped document."""
    assembled = assemble(ClubBuild.model_validate(build))
    shaft = discretize_shaft(assembled, chain.n_links)
    if not math.isclose(shaft.length_m, chain.club.length_m, rel_tol=1e-12):
        raise ValueError("Assembled length must match the prescribed chain")
    head = shaft.mounted_head
    if head is None:
        raise ValueError("Missing terminal head mass properties")
    terminal = next(body for body in doc["bodies"] if body["name"] == doc["tip_body"])
    (solid,) = [s for s in terminal["solids"] if s["name"].endswith("/Clubhead")]
    # The native emitter shifts each solid's CG inertia only once.
    placement = np.eye(4)
    placement[:3, 3] = doc["tip_point_m"]
    solid.update(
        placement=placement.tolist(),
        mass_kg=head.mass_kg,
        com_m=list(head.tip_to_cg_m),
        inertia_com_kg_m2=np.asarray(head.inertia_cg_kg_m2).tolist(),
    )


def chain_model(
    chain: cs.ShaftChain, dt_s: float, *, build: ClubBuild | None = None
) -> Any:
    """Clamped chain MJCF with a free joint on the club body (RK4 option)."""
    import mujoco

    from src.engines.physics_engines.mujoco.python.shaft_chain_mjcf import (
        export_clamped_shaft_mjcf,
    )

    doc = cs.clamped_shaft_document(chain, gravity=_GRAVITY_VECTOR_M_S2)
    if build is not None:
        _load_tip(doc, chain, build)
    xml = export_clamped_shaft_mjcf(doc)
    tag = f'<body name="{doc["bodies"][1]["name"]}" pos="0 0 0" quat="1 0 0 0">'
    if tag not in xml or "<option gravity" not in xml:
        raise RuntimeError("unexpected clamped-shaft MJCF layout")
    xml = xml.replace(tag, tag + '<freejoint name="grip_root" />', 1)
    xml = xml.replace(
        "<option gravity", f'<option timestep="{dt_s}" integrator="RK4" gravity', 1
    )
    return mujoco.MjModel.from_xml_string(xml)


@dataclass(frozen=True)
class ShaftRun:
    """Shaft state and head kinematics along one grip-driven run.

    Deflections and ``*_delta_deg`` are bent minus straight (rigid club in the
    same hand motion); face delta + is more open, loft delta + is the face
    normal tilted up, lie delta + is a shaft axis closer to the ground.
    ``tip_deflection_m`` is the tip-site displacement caused by the bend.
    ``impact_chain_club_m`` holds the chain joint centres then the tip site
    at impact, ``(n_links + 1, 3)`` in the rigid club-body frame (``None``
    when not recorded; see :mod:`shaft_shape`).
    ``max_grip_deviation_m`` is the largest distance between the simulated
    club-body origin and its prescribed position over the run (``None`` when
    not recorded). The hands are prescribed, so anything but 0.0 is a defect.
    ``static_bend_residual_rad`` is the largest net joint torque divided by its
    stiffness, rad, over the three static bends that set the start (``None``
    when not recorded). Zero is equilibrium; the simulation does not start from
    a bend whose residual reaches 1e-12.
    ``step_stability_number`` is the integration step times the fastest rate of
    the chain, linearised at the start (``None`` when not recorded). RK4 is
    unstable from about 2.6 to 2.9, depending on the kind of motion.
    """

    times_s: np.ndarray
    chain_q: np.ndarray
    tip_deflection_m: np.ndarray
    head_centre_m: np.ndarray
    head_velocity_mps: np.ndarray
    rigid_centre_m: np.ndarray
    rigid_velocity_mps: np.ndarray
    tip_rotation: np.ndarray
    rigid_rotation: np.ndarray
    face_delta_deg: np.ndarray
    loft_delta_deg: np.ndarray
    lie_delta_deg: np.ndarray
    repaired_times_s: np.ndarray
    impact_chain_club_m: np.ndarray | None = None
    max_grip_deviation_m: float | None = None
    static_bend_residual_rad: float | None = None
    step_stability_number: float | None = None
    tip_world_m: np.ndarray | None = None
    mounted_build_id: str | None = None

    def __post_init__(self) -> None:
        residual = self.static_bend_residual_rad
        if residual is None:
            return
        if isinstance(residual, (bool, np.bool_)) or not isinstance(
            residual, numbers.Real
        ):
            raise TypeError("static_bend_residual_rad must be a real number")
        value = float(residual)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("static_bend_residual_rad must be finite and >= 0")
        object.__setattr__(self, "static_bend_residual_rad", value)

    @property
    def head_speed_mps(self) -> np.ndarray:
        """Bent-shaft face-centre speed per record."""
        return np.linalg.norm(self.head_velocity_mps, axis=1)

    @property
    def rigid_head_speed_mps(self) -> np.ndarray:
        """Rigid-club face-centre speed per record."""
        return np.linalg.norm(self.rigid_velocity_mps, axis=1)

    @property
    def peak_tip_deflection_m(self) -> float:
        """Largest tip deflection over the whole run."""
        return float(np.max(np.linalg.norm(self.tip_deflection_m, axis=1)))

    def index_mask_until(self, t_end_s: float) -> np.ndarray:
        """Samples up to ``t_end_s``, including one a float rounding past it.

        Raises:
            TypeError: ``t_end_s`` is not a real number.
            ValueError: ``t_end_s`` is not finite or before the run starts.
        """
        if isinstance(t_end_s, bool) or not isinstance(t_end_s, numbers.Real):
            raise TypeError("t_end_s must be a real number")
        if not np.isfinite(t_end_s):
            raise ValueError("t_end_s must be finite")
        keep = self.times_s <= t_end_s + _TIME_RTOL * max(1.0, abs(t_end_s))
        if not np.any(keep):
            raise ValueError("t_end_s is before the run starts")
        return keep

    def local_deflection_until_m(self, t_end_s: float) -> tuple[np.ndarray, np.ndarray]:
        """``(times_s, deflection)`` up to ``t_end_s``, rigid club frame (m).

        When ``t_end_s`` falls between two records, a sample linearly
        interpolated at ``t_end_s`` is appended; nothing is extrapolated.

        Raises:
            TypeError: ``t_end_s`` is not a real number.
            ValueError: ``t_end_s`` is not finite or before the run starts.
        """
        keep = self.index_mask_until(t_end_s)
        local = np.einsum("nji,nj->ni", self.rigid_rotation, self.tip_deflection_m)
        times, out = self.times_s[keep], local[keep]
        gap_s = _TIME_RTOL * max(1.0, abs(t_end_s))
        if times.size < self.times_s.size and t_end_s - times[-1] > gap_s:
            end = [np.interp(t_end_s, self.times_s, local[:, j]) for j in range(3)]
            times, out = np.append(times, t_end_s), np.vstack([out, end])
        return times, out

    def peak_tip_deflection_until_m(self, t_end_s: float) -> float:
        """Peak tip deflection up to and including ``t_end_s``.

        Use the impact time: after it the grip motion is extrapolated and no
        ball load acts on the head, so the bend there is not physical.

        Raises:
            ValueError: ``t_end_s`` is before the first recorded time.
        """
        _, local = self.local_deflection_until_m(t_end_s)
        return float(np.max(np.linalg.norm(local, axis=1)))

    def at(self, name: str, t: float) -> float:
        """Linear interpolation of the scalar series ``name`` at time ``t``."""
        return float(np.interp(t, self.times_s, getattr(self, name)))

    def at_vector_norm(self, name: str, t: float) -> float:
        """Norm of the (n, 3) series ``name`` interpolated at time ``t``."""
        series = getattr(self, name)
        return float(
            np.linalg.norm([np.interp(t, self.times_s, series[:, j]) for j in range(3)])
        )


def _angles(n: np.ndarray, x_t: np.ndarray, y_t: np.ndarray) -> tuple[float, float]:
    """``(face heading, loft)`` in degrees of a face normal (heading + = open)."""
    u = n / np.linalg.norm(n)
    return (
        math.degrees(math.atan2(-(u @ y_t), u @ x_t)),
        math.degrees(math.asin(float(np.clip(u @ _UP, -1.0, 1.0)))),
    )


def _lie_deg(axis: np.ndarray, y_t: np.ndarray) -> float:
    """Shaft angle above the ground seen along the target line."""
    return math.degrees(math.atan2(abs(axis @ _UP), abs(axis @ y_t)))


class _ChainSim:
    """Chain coordinates under the prescribed free-joint club-body motion."""

    def __init__(self, model: Any, motion: GripMotion) -> None:
        import mujoco

        self.mujoco, self.m, self.motion = mujoco, model, motion
        self.d = mujoco.MjData(model)
        self.nc = model.nv - 6
        self.M = np.zeros((model.nv, model.nv))
        self.stiff = np.asarray(model.jnt_stiffness)[1:].copy()
        self.start_bend_residual_rad: float | None = None
        self._tracking_start_residual = False

    def set_state(self, t: float, qc: np.ndarray, vc: np.ndarray) -> np.ndarray:
        """Load pose and chain state at ``t``; return the root acceleration."""
        R, po, vo, w, ao, al = self.motion.state(t)
        x, y, z, wq = Rotation.from_matrix(R).as_quat()
        self.d.qpos[:7], self.d.qpos[7:] = np.concatenate([po, [wq, x, y, z]]), qc
        self.d.qvel[:6], self.d.qvel[6:] = np.concatenate([vo, R.T @ w]), vc
        return np.concatenate([ao, R.T @ al])

    def accel(self, t: float, qc: np.ndarray, vc: np.ndarray) -> np.ndarray:
        """Chain coordinate acceleration at ``t``."""
        a_root = self.set_state(t, qc, vc)
        self.mujoco.mj_forward(self.m, self.d)
        self.mujoco.mj_fullM(self.m, self.M, self.d.qM)
        f = self.d.qfrc_passive - self.d.qfrc_bias
        return np.linalg.solve(self.M[6:, 6:], f[6:] - self.M[6:, :6] @ a_root)

    def quasi_static_with_residual(self, t: float) -> tuple[np.ndarray, float]:
        """Chain deflection at rest relative to the grip, with its load residual.

        The residual is the largest net joint torque divided by its stiffness,
        rad, at the bend that is returned, however that bend was found. It is
        below ``_QUASI_STATIC_TOL``, and no joint is bent by a right angle or
        more: a soft joint also balances folded over, and that is not the bend
        of the shaft. A fixed-point iteration finds most bends. For soft shafts
        and short lead-ins it can oscillate, and the size of its last step
        cannot certify equilibrium (#17343). The same equations are then solved
        from the straight shaft with Powell's hybrid method, and a bend with no
        verified equilibrium raises ``FloatingPointError``. The last step of an
        abandoned iteration is not reported: it says nothing about the bend the
        run starts from.
        """
        vc = np.zeros(self.nc)

        def correction(q: np.ndarray) -> np.ndarray:
            """Net joint torque divided by stiffness, in radians."""
            if not np.all(np.isfinite(q)):
                raise FloatingPointError(f"nonfinite static bend at t={t:.6f} s")
            acceleration = self.accel(t, q, vc)  # refreshes M for this trial pose
            step = (self.M[6:, 6:] @ acceleration) / self.stiff
            if not np.all(np.isfinite(step)):
                raise FloatingPointError(f"nonfinite static bend load at t={t:.6f} s")
            return step

        def load(q: np.ndarray) -> float:
            """Load left at ``q``; infinite for a shaft that is folded over."""
            if not np.max(np.abs(q), initial=0.0) < _MAX_STATIC_BEND_RAD:
                return math.inf
            return float(np.max(np.abs(correction(q)), initial=0.0))

        qc = np.zeros(self.nc)
        residual = math.inf
        for _ in range(_QUASI_STATIC_ITERATIONS):
            step = correction(qc)
            qc = qc + step
            if np.max(np.abs(step), initial=0.0) < _QUASI_STATIC_TOL:
                residual = load(qc)
                break

        if not residual < _QUASI_STATIC_TOL:
            solution = root(correction, np.zeros(self.nc), tol=_QUASI_STATIC_TOL)
            qc = np.asarray(solution.x)
            residual = load(qc)
            if not residual < _QUASI_STATIC_TOL:
                raise FloatingPointError(
                    f"static bend did not converge at t={t:.6f} s: no static "
                    "equilibrium was found; try a longer lead-in or a stiffer shaft"
                )

        if self._tracking_start_residual:
            current = self.start_bend_residual_rad
            self.start_bend_residual_rad = (
                residual if current is None else max(current, residual)
            )
        return qc, residual

    def quasi_static(self, t: float) -> np.ndarray:
        """Chain deflection at rest relative to the grip (zero chain accel)."""
        return self.quasi_static_with_residual(t)[0]

    def static_bend_rate(self, t: float) -> np.ndarray:
        """Rate of the quasi-static bend at ``t``, by central difference (#17197).

        The prescribed hand motion moves the static bend, so a run that starts
        with zero chain velocity starts at rest inside a moving solution and
        rings instead of tracking it.
        """
        h = _STATIC_RATE_STEP_S
        return (self.quasi_static(t + h) - self.quasi_static(t - h)) / (2.0 * h)

    def fastest_rate(self, t0: float, qc: np.ndarray) -> float:
        """Largest eigenvalue magnitude (1/s) of the chain linearised at ``qc``.

        Springs, joint damping and the mass matrix enter; the damping is
        proportional to the stiffness, so with four or more links it is the
        damping, not the highest natural frequency, that sets the rate.
        """
        self.accel(t0, qc, np.zeros(self.nc))
        inverse = np.linalg.inv(self.M[6:, 6:])
        damping = np.asarray(self.m.dof_damping)[6:]
        system = np.block(
            [
                [np.zeros((self.nc, self.nc)), np.eye(self.nc)],
                [-inverse * self.stiff, -inverse * damping],
            ]
        )
        return float(np.max(np.abs(np.linalg.eigvals(system))))

    def run(self, t0: float, t1: float, dt: float, every: int):
        """RK4 integration; returns recorded ``times, qc, vc``.

        The chain starts at the quasi-static bend at ``t0`` and its own rate
        there (#17197). The rate alone does not cancel the start transient: the
        bend also accelerates, so the first tens of milliseconds still carry a
        residual of the order of that acceleration and a club-speed difference
        across a lead-in sweep keeps a small dependence on ``lead_in_s``. The
        flex sweep discloses that residual.
        """
        self.start_bend_residual_rad = None
        self._tracking_start_residual = True
        try:
            qc, vc = self.quasi_static(t0), self.static_bend_rate(t0)
        finally:
            self._tracking_start_residual = False
        rec = [(t0, qc, vc)]
        for k in range(int(round((t1 - t0) / dt))):
            t = t0 + k * dt
            k1v = self.accel(t, qc, vc)
            k2q = vc + dt / 2 * k1v
            k2v = self.accel(t + dt / 2, qc + dt / 2 * vc, k2q)
            k3q = vc + dt / 2 * k2v
            k3v = self.accel(t + dt / 2, qc + dt / 2 * k2q, k3q)
            k4q = vc + dt * k3v
            k4v = self.accel(t + dt, qc + dt * k3q, k4q)
            qc = qc + dt / 6 * (vc + 2 * k2q + 2 * k3q + k4q)
            vc = vc + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            if not np.all(np.isfinite(qc)):
                raise FloatingPointError(f"chain diverged at t={t:.4f} s")
            if (k + 1) % every == 0:
                rec.append((t0 + (k + 1) * dt, qc, vc))
        return tuple(np.array(c) for c in zip(*rec, strict=True))


def _head_series(sim: _ChainSim, times, qcs, vcs, head, target) -> dict:
    """Head kinematics and bend deltas along a run (bent minus straight)."""
    mj, m, d = sim.mujoco, sim.m, sim.d
    from src.engines.physics_engines.mujoco.python.shaft_chain_mjcf import TIP_SITE

    site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, TIP_SITE)
    tip_body = int(m.site_bodyid[site])
    off = head.centre_club_m - np.array([0.0, 0.0, cm.HEAD_HEIGHT_M])
    y_t = np.cross(_UP, target)
    jacp, n = np.zeros((3, m.nv)), len(times)
    out: dict[str, np.ndarray] = {
        k: np.zeros((n, 3)) for k in ("defl", "centre", "vel", "rc", "rv", "tip")
    }
    out |= {k: np.zeros((n, 3, 3)) for k in ("R_tip", "R_rigid")}
    out |= {k: np.zeros(n) for k in ("face", "loft", "lie", "grip_dev")}
    club = int(m.jnt_bodyid[0])
    for i, t in enumerate(times):
        sim.set_state(t, qcs[i], vcs[i])
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        R, p = d.site_xmat[site].reshape(3, 3).copy(), d.site_xpos[site].copy()
        out["tip"][i] = p
        centre = R @ off + p
        mj.mj_jac(m, d, jacp, None, centre, tip_body)
        d.qpos[7:] = 0.0  # straight chain: the rigid club in the same motion
        mj.mj_kinematics(m, d)
        Rs = d.site_xmat[site].reshape(3, 3).copy()
        Rm, po, vo, w, _, _ = sim.motion.state(t)
        out["grip_dev"][i] = np.linalg.norm(d.xpos[club] - po)
        out["defl"][i], out["R_tip"][i], out["R_rigid"][i] = (
            p - d.site_xpos[site],
            R,
            Rm,
        )
        out["centre"][i], out["vel"][i] = centre, jacp @ d.qvel
        out["rc"][i] = Rs @ off + d.site_xpos[site]
        out["rv"][i] = vo + np.cross(w, Rm @ head.centre_club_m)
        (fb, lb), (fs, ls) = (
            _angles(R @ head.normal_club, target, y_t),
            _angles(Rs @ head.normal_club, target, y_t),
        )
        out["face"][i], out["loft"][i] = fb - fs, lb - ls
        out["lie"][i] = _lie_deg(R[:, 1], y_t) - _lie_deg(Rs[:, 1], y_t)
    return out


def _impact_chain_points(sim: _ChainSim, times, qcs, impact_s: float) -> np.ndarray:
    """Chain joint centres then the tip site at impact, in the club-body frame.

    The chain coordinates are interpolated linearly at ``impact_s``.
    """
    mj, m, d = sim.mujoco, sim.m, sim.d
    from src.engines.physics_engines.mujoco.python.shaft_chain_mjcf import TIP_SITE

    qc = np.array([np.interp(impact_s, times, q) for q in np.asarray(qcs).T])
    sim.set_state(impact_s, qc, np.zeros_like(qc))
    mj.mj_kinematics(m, d)
    club = int(m.jnt_bodyid[0])
    joints = [int(m.body_jntadr[b]) for b in range(club + 1, m.nbody)]
    site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, TIP_SITE)
    world = np.vstack([d.xanchor[joints], d.site_xpos[site][None, :]])
    rotation = d.xmat[club].reshape(3, 3)
    return (world - d.xpos[club]) @ rotation


def simulate_grip_driven_shaft(
    track: ClubPoseTrack,
    chain: cs.ShaftChain,
    head: HeadGeometry,
    impact_time_s: float,
    settings: FittingSettings | None = None,
    target_direction: tuple[float, float, float] = (1.0, 0.0, 0.0),
    *,
    build: ClubBuild | None = None,
) -> ShaftRun:
    """Run ``chain`` under the grip motion of ``track`` up to just past impact.

    Simulation starts ``settings.lead_in_s`` before ``impact_time_s`` from the
    quasi-static bend and ends ``settings.post_impact_s`` after it. Only pose
    samples before impact drive the motion; the tail is extrapolated. Same
    hand motion for every shaft: the golfer does not adapt to the flex.

    Args:
        target_direction: horizontal target-line direction, only used to
            express the face, loft and lie deltas (world z is up).

    Postcondition: all series share ``times_s`` and are finite.

    Raises:
        ValueError: the track does not cover the lead-in, a non-finite
            impact time, or a target direction that is not horizontal.
        FloatingPointError: the initial bend or either bend used for its rate
            cannot be verified, or the chain diverges during integration.
    """
    cfg = settings or load_settings()
    if not math.isfinite(impact_time_s):
        raise ValueError("impact_time_s must be finite")
    target = unit_vector("target_direction", target_direction)
    if abs(target @ _UP) > _HORIZONTAL_TOL:
        raise ValueError("target_direction must be horizontal")
    t0 = impact_time_s - cfg.lead_in_s
    before = track.times_s[track.times_s < impact_time_s]
    if len(before) == 0 or track.times_s[0] > t0 - cfg.history_before_start_s:
        raise ValueError("pose track must cover the lead-in and its history")
    motion = GripMotion(
        track,
        grip_point_in_club(chain.club),
        t0 - cfg.history_before_start_s,
        float(before[-1]),
        cfg,
    )
    sim = _ChainSim(chain_model(chain, cfg.integration_dt_s, build=build), motion)
    t_end = impact_time_s + cfg.post_impact_s
    if t_end > motion.t_range[1]:
        raise ValueError("extend_s is too short to cover post_impact_s")
    times, qcs, vcs = sim.run(t0, t_end, cfg.integration_dt_s, cfg.record_every)
    o = _head_series(sim, times, qcs, vcs, head, target)
    logger.info(
        "grip-driven run: %d records, %d repaired",
        len(times),
        len(motion.repaired_times_s),
    )
    return ShaftRun(
        times,
        qcs,
        o["defl"],
        o["centre"],
        o["vel"],
        o["rc"],
        o["rv"],
        o["R_tip"],
        o["R_rigid"],
        o["face"],
        o["loft"],
        o["lie"],
        motion.repaired_times_s,
        _impact_chain_points(sim, times, qcs, impact_time_s),
        float(np.max(o["grip_dev"])),
        tip_world_m=o["tip"],
        mounted_build_id=build.build_id if build is not None else None,
        static_bend_residual_rad=sim.start_bend_residual_rad,
        step_stability_number=cfg.integration_dt_s * sim.fastest_rate(t0, qcs[0]),
    )
