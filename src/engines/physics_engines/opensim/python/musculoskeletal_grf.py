"""Ground-reaction estimation for the musculoskeletal swing (issue #11617).

The matched swing has no measured ground-reaction forces and the golf humanoid has
no foot-ground contact model.  Without ground forces the leg joint torques that
inverse dynamics returns are meaningless (the stance leg would have to be
weightless), so the missing external wrench is *estimated from the kinematics*:

1. Inverse dynamics with every force element off gives the six pelvis (root)
   generalised forces that the ground would have to supply.
2. Each foot carries two sole points (heel, ball).  Per frame, non-negative
   friction-pyramid weights are found by regularised NNLS so that the pelvis
   generalised forces of the point forces equal the required wrench.
3. The resulting forces are written as an OpenSim ``ExternalLoads`` file.

The distribution of force between two feet and between heel and ball is
statically indeterminate; the minimum-norm choice is an assumption, not a
measurement.  Leg-muscle forces inherit that uncertainty.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import lsq_linear, nnls

from src.engines.physics_engines.opensim.python.musculoskeletal_swing import (
    ROOT_COORDINATES,
    write_sto,
)
from src.shared.python.contracts import PreconditionError, ensure, require
from src.shared.python.engine_core.opensim_runtime import import_opensim

DEFAULT_FRICTION = 1.0
DEFAULT_SOLE_OFFSET_M = 0.025
DEFAULT_RIDGE = 5e-2
DEFAULT_TEMPORAL_WEIGHT = 0.0
#: Row weight of the net-wrench equality block relative to the unit-weight ridge
#: and temporal rows. Justified in the ground-reaction calculation reference
#: (manuals/upstreamdrift/chapters/10-ground-reaction.qmd, "Kinematic Estimate").
DEFAULT_WRENCH_EQUALITY_SCALE = 1e4
#: Upper bounds on temporal and ridge weights relative to ``wrench_equality_scale**2``
#: so regularization cannot trade away net-wrench preservation.
MAX_TEMPORAL_TO_EQUALITY_RATIO = 1e-6
MAX_RIDGE_TO_EQUALITY_RATIO = 1e-1
#: A frame is refused when the regularized net-wrench residual exceeds the best
#: residual any non-negative weights can reach by more than this fraction of the
#: required-wrench norm. Regularization may choose among exact distributions but
#: may not trade the wrench away.
WRENCH_PRESERVATION_RTOL = 1e-4
DEFAULT_CONTACT_HEIGHT_TOL_M = 0.12
_FD_STEP = 1e-5


@dataclass(frozen=True)
class ContactPoint:
    """A sole point rigidly attached to a body."""

    name: str
    body: str
    local: tuple[float, float, float]
    foot: str = "r"


def _has_bool_element(obj: object) -> bool:
    """Return True if a sequence or array contains any bool element."""
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == bool
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_element(item) for item in obj)
    return False


def _validated_prev_forces(prev_forces: object) -> np.ndarray:
    """Return a read-only finite float64 ``(n, 3)`` copy of ``prev_forces``."""
    if not isinstance(prev_forces, np.ndarray) and _has_bool_element(prev_forces):
        raise PreconditionError(
            "prev_forces must have real numeric dtype (not bool)",
            type(prev_forces).__name__,
        )
    raw = np.asarray(prev_forces)
    if (
        raw.dtype == bool
        or np.issubdtype(raw.dtype, np.bool_)
        or not (
            np.issubdtype(raw.dtype, np.floating)
            or np.issubdtype(raw.dtype, np.integer)
        )
    ):
        raise PreconditionError(
            f"prev_forces must have real numeric dtype (not bool), got {raw.dtype}"
        )
    arr = np.array(raw, dtype=float, copy=True)
    if arr.ndim != 2 or arr.shape[1] != 3 or not bool(np.all(np.isfinite(arr))):
        raise PreconditionError("prev_forces must have finite shape (n, 3)", arr.shape)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class TemporalWrenchConfig:
    """Settings for temporal continuity regularization and exact net-wrench preservation."""

    prev_forces: np.ndarray | None = None
    temporal_weight: float = DEFAULT_TEMPORAL_WEIGHT
    wrench_equality_scale: float = DEFAULT_WRENCH_EQUALITY_SCALE

    def __post_init__(self) -> None:
        if self.prev_forces is not None:
            object.__setattr__(
                self, "prev_forces", _validated_prev_forces(self.prev_forces)
            )
        tw = _require_real(self.temporal_weight, "temporal_weight", minimum=0.0)
        scale = _require_real(
            self.wrench_equality_scale, "wrench_equality_scale", strictly=True
        )
        if math.sqrt(tw / MAX_TEMPORAL_TO_EQUALITY_RATIO) > scale:
            raise PreconditionError(
                "temporal_weight exceeds maximum ratio of wrench_equality_scale**2",
                tw,
            )


def _require_real(
    value: object, name: str, *, minimum: float = 0.0, strictly: bool = False
) -> float:
    """Require a finite real (not bool) at or above ``minimum`` (above if strict)."""
    if not (isinstance(value, numbers.Real) and not isinstance(value, bool)):
        raise PreconditionError(
            f"{name} must be a real number, not {type(value).__name__}"
        )
    try:
        number = float(value)
    except OverflowError as exc:
        raise PreconditionError(f"{name} overflows float64: {value!r}") from exc
    above = number > minimum if strictly else number >= minimum
    bound = ">" if strictly else ">="
    if not (math.isfinite(number) and above):
        raise PreconditionError(f"{name} must be finite and {bound} {minimum}", value)
    return number


@dataclass(frozen=True)
class GroundReactionSettings:
    """Tuning settings of ``estimate_ground_reactions`` (defaults are module settings).

    Attributes:
        mu: friction coefficient (pyramid half-width per unit normal force).
        height_tol_m: a point is in contact when within this of the lowest point.
        ridge: min-norm weight spreading force over the available sole points.
        keep_external: leave ``ExternalForce`` elements in the model applied.
        temporal_weight: temporal continuity weight ``lambda`` (0 disables it).
        wrench_equality_scale: row weight of the net-wrench equality block.
    """

    mu: float = DEFAULT_FRICTION
    height_tol_m: float = DEFAULT_CONTACT_HEIGHT_TOL_M
    ridge: float = DEFAULT_RIDGE
    keep_external: bool = False
    temporal_weight: float = DEFAULT_TEMPORAL_WEIGHT
    wrench_equality_scale: float = DEFAULT_WRENCH_EQUALITY_SCALE

    def __post_init__(self) -> None:
        _require_real(self.mu, "mu", strictly=True)
        _require_real(self.height_tol_m, "height_tol_m")
        ridge_val = _require_real(self.ridge, "ridge", strictly=True)
        if not isinstance(self.keep_external, bool):
            raise PreconditionError("keep_external must be a bool", self.keep_external)
        cfg = TemporalWrenchConfig(
            temporal_weight=self.temporal_weight,
            wrench_equality_scale=self.wrench_equality_scale,
        )
        if (
            math.sqrt(ridge_val / MAX_RIDGE_TO_EQUALITY_RATIO)
            > cfg.wrench_equality_scale
        ):
            raise PreconditionError(
                "ridge exceeds maximum ratio of wrench_equality_scale**2",
                ridge_val,
            )

    def temporal(self, prev_forces: np.ndarray | None) -> TemporalWrenchConfig:
        """Per-frame temporal config carrying these weights."""
        return TemporalWrenchConfig(
            prev_forces=prev_forces,
            temporal_weight=self.temporal_weight,
            wrench_equality_scale=self.wrench_equality_scale,
        )


def default_contact_points(
    sole_offset_m: float = DEFAULT_SOLE_OFFSET_M,
) -> tuple[ContactPoint, ...]:
    """Medial/lateral heel and ball sole points of both feet (8 points).

    Heel points sit on the calcaneus body, ball points on the toes (MTP) body;
    two lateral positions per row give the contact patch a finite width so a
    centre of pressure can move across the foot.
    """
    require(sole_offset_m >= 0.0, "sole_offset_m must be non-negative")
    pts: list[ContactPoint] = []
    for side in ("r", "l"):
        for row, body, x, z in (
            ("heel", "calcn", -0.02, 0.03),
            ("ball", "toes", 0.02, 0.045),
        ):
            for tag, sign in (("a", 1.0), ("b", -1.0)):
                pts.append(
                    ContactPoint(
                        f"{row}_{tag}_{side}",
                        f"{body}_{side}",
                        (x, -sole_offset_m, sign * z),
                        side,
                    )
                )
    return tuple(pts)


def friction_generators(mu: float) -> np.ndarray:
    """Four friction-pyramid edge directions ``(±mu, 1, ±mu)``, shape ``(4, 3)``."""
    require(mu > 0.0, "friction coefficient must be positive")
    return np.array(
        [[mu, 1.0, mu], [mu, 1.0, -mu], [-mu, 1.0, mu], [-mu, 1.0, -mu]], dtype=float
    )


def _build_contact_nnls_system(
    required: np.ndarray,
    cols: np.ndarray,
    idx: list[int],
    gens: np.ndarray,
    ridge: float,
    cfg: TemporalWrenchConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble weighted NNLS system with exact net-wrench equality and temporal prior."""
    prior = np.zeros(cols.shape[1])
    prior[: 4 * len(idx)] = max(float(required[4]), 0.0) / (4.0 * len(idx))
    a_blocks = [
        cfg.wrench_equality_scale * cols,
        np.sqrt(ridge) * np.eye(cols.shape[1]),
    ]
    b_blocks = [
        cfg.wrench_equality_scale * required,
        np.sqrt(ridge) * prior,
    ]
    if cfg.prev_forces is not None and cfg.temporal_weight > 0.0:
        temp_mat = np.zeros((3 * len(idx), cols.shape[1]))
        temp_rhs = np.zeros(3 * len(idx))
        for slot, i in enumerate(idx):
            temp_mat[3 * slot : 3 * slot + 3, 4 * slot : 4 * slot + 4] = gens.T
            temp_rhs[3 * slot : 3 * slot + 3] = cfg.prev_forces[i]
        sqrt_tw = np.sqrt(cfg.temporal_weight)
        a_blocks.append(sqrt_tw * temp_mat)
        b_blocks.append(sqrt_tw * temp_rhs)
    return np.vstack(a_blocks), np.concatenate(b_blocks)


def _require_wrench_preservation(
    cols: np.ndarray, required: np.ndarray, residual: float
) -> None:
    """Refuse a frame whose regularization traded the net wrench away.

    The best residual any non-negative weight vector can reach is solved without
    regularization. The regularized residual may exceed it by at most
    ``WRENCH_PRESERVATION_RTOL`` of the required-wrench norm; beyond that the
    regularization, not the friction cone, is what limits the wrench.
    """
    best = lsq_linear(cols, required, bounds=(0.0, np.inf))
    minimum = float(np.linalg.norm(cols @ best.x - required))
    tolerance = WRENCH_PRESERVATION_RTOL * max(1.0, float(np.linalg.norm(required)))
    if residual > minimum + tolerance:
        raise PreconditionError(
            "regularization degrades net-wrench preservation beyond tolerance",
            (residual, minimum),
        )


def solve_contact_forces(
    required: np.ndarray,
    jacobians: np.ndarray,
    active: np.ndarray,
    *,
    feet: tuple[str, ...] | None = None,
    spin_generalised: np.ndarray | None = None,
    mu: float = DEFAULT_FRICTION,
    ridge: float = 1e-4,
    temporal: TemporalWrenchConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Find non-negative-vertical, friction-limited point forces for one frame.

    Args:
        required: ``(6,)`` root generalised force the ground must supply.
        jacobians: ``(n_points, 3, 6)`` point-position Jacobians w.r.t. the root.
        active: ``(n_points,)`` bool; inactive points carry zero force.
        feet: foot label per point; with ``spin_generalised`` each foot that has
            an active point may also apply a free vertical (spin) moment.
        spin_generalised: ``(6,)`` root generalised force of a unit vertical moment.
        mu: friction coefficient (pyramid half-width per unit normal force).
        ridge: Tikhonov weight pulling the pyramid weights towards an equal
            share of the required vertical force (tie-break prior).
        temporal: optional ``TemporalWrenchConfig`` for temporal continuity
            regularization ``lambda * ||w_k - w_{k-1}||^2`` and equality scaling.

    Returns:
        ``(forces (n, 3), spin (n,), residual_norm)``.  The spin moment of a foot
        is reported on that foot's first active point; all in ground axes.

    Raises:
        ValueError: on inconsistent shapes or invalid regularization settings,
            or when the regularization degrades net-wrench preservation beyond
            ``WRENCH_PRESERVATION_RTOL`` of the required-wrench norm.
    """
    if required.shape != (6,):
        raise PreconditionError("required must have shape (6,)", required.shape)
    if jacobians.ndim != 3 or jacobians.shape[1:] != (3, 6):
        raise PreconditionError("jacobians must have shape (n, 3, 6)", jacobians.shape)
    n = jacobians.shape[0]
    if active.shape != (n,):
        raise PreconditionError("active must have shape (n,)", active.shape)
    ridge_val = _require_real(ridge, "ridge", strictly=True)
    if temporal is not None and not isinstance(temporal, TemporalWrenchConfig):
        raise TypeError(
            f"temporal must be TemporalWrenchConfig or None, got {type(temporal).__name__}"
        )
    cfg = temporal or TemporalWrenchConfig()
    if math.sqrt(ridge_val / MAX_RIDGE_TO_EQUALITY_RATIO) > cfg.wrench_equality_scale:
        raise PreconditionError(
            "ridge exceeds maximum ratio of wrench_equality_scale**2",
            ridge_val,
        )
    if cfg.prev_forces is not None and cfg.prev_forces.shape != (n, 3):
        raise PreconditionError(
            "prev_forces must have finite shape (n, 3)", cfg.prev_forces.shape
        )
    gens = friction_generators(mu)
    forces = np.zeros((n, 3))
    spin = np.zeros(n)
    idx = [int(i) for i in np.flatnonzero(active)]
    if not idx:
        return forces, spin, float(np.linalg.norm(required))
    blocks = [(jacobians[i].T @ gens.T) for i in idx]
    spin_owner: list[int] = []
    if spin_generalised is not None and feet is not None:
        for foot in dict.fromkeys(feet[i] for i in idx):
            owner = next(i for i in idx if feet[i] == foot)
            spin_owner.append(owner)
            blocks.append(np.column_stack([spin_generalised, -spin_generalised]))
    cols = np.concatenate(blocks, axis=1)
    a, b = _build_contact_nnls_system(required, cols, idx, gens, ridge, cfg)
    lam, _ = nnls(a, b, maxiter=4000)
    for slot, i in enumerate(idx):
        forces[i] = gens.T @ lam[4 * slot : 4 * slot + 4]
    base = 4 * len(idx)
    for slot, owner in enumerate(spin_owner):
        spin[owner] = lam[base + 2 * slot] - lam[base + 2 * slot + 1]
    residual = float(np.linalg.norm(cols @ lam - required))
    _require_wrench_preservation(cols, required, residual)
    ensure(bool(np.all(forces[:, 1] >= -1e-9)), "vertical force must be >= 0", forces)
    return forces, spin, residual


def _mobility_indices(model: Any, state: Any, names: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in names:
        coord = model.getCoordinateSet().get(name)
        state.updU().setToZero()
        coord.setSpeedValue(state, 1.0)
        u = state.getU().to_numpy()
        out[name] = int(np.argmax(np.abs(u)))
    state.updU().setToZero()
    return out


def _pelvis_rotation(model: Any, state: Any) -> np.ndarray:
    model.realizePosition(state)
    mat = model.getBodySet().get("pelvis").getTransformInGround(state).R().asMat33()
    return np.array([[mat.get(i, j) for j in range(3)] for i in range(3)])


def _force_free_copy(model: Any, *, keep_external: bool = False) -> Any:
    """Copy of ``model`` with every force disabled.

    ``keep_external`` leaves ``ExternalForce`` elements (e.g. the club hand
    wrench) applied, so a ground-reaction estimate sees them.
    """
    osim = import_opensim()
    free = osim.Model(model)
    forces = free.updForceSet()
    for i in range(forces.getSize()):
        force = forces.get(i)
        if keep_external and force.getConcreteClassName() == "ExternalForce":
            continue
        force.set_appliesForce(False)
    if not keep_external:
        free.finalizeFromProperties()
        for comp in free.getComponentsList():
            if comp.getConcreteClassName() == "ExternalForce":
                osim.ExternalForce.safeDownCast(comp).set_appliesForce(False)
    free.initSystem()
    return free


def _root_jacobian(
    root_coords: list[Any], state: Any, positions: Any, n_points: int
) -> np.ndarray:
    """Central-difference Jacobian ``(P, 3, 6)`` of sole points w.r.t. root coordinates."""
    jac = np.zeros((n_points, 3, 6))
    for j, rc in enumerate(root_coords):
        v0 = rc.getValue(state)
        rc.setValue(state, v0 + _FD_STEP, False)
        plus = positions(state)
        rc.setValue(state, v0 - _FD_STEP, False)
        minus = positions(state)
        rc.setValue(state, v0, False)
        jac[:, :, j] = (plus - minus) / (2 * _FD_STEP)
    return jac


def _spin_generalised(model: Any, root_coords: list[Any], state: Any) -> np.ndarray:
    """Generalised force of a unit ground-vertical moment: ``J_omega^T e_y``."""
    rot0 = _pelvis_rotation(model, state)
    spin_gen = np.zeros(6)
    for j in range(3):
        v0 = root_coords[j].getValue(state)
        root_coords[j].setValue(state, v0 + _FD_STEP, False)
        rp = _pelvis_rotation(model, state)
        root_coords[j].setValue(state, v0 - _FD_STEP, False)
        rm = _pelvis_rotation(model, state)
        root_coords[j].setValue(state, v0, False)
        skew = ((rp - rm) / (2 * _FD_STEP)) @ rot0.T
        spin_gen[j] = (skew[0, 2] - skew[2, 0]) / 2.0  # omega_y
    return spin_gen


def _set_frame(
    free: Any,
    state: Any,
    mob: dict[str, int],
    coords: dict[str, np.ndarray],
    vel: dict[str, np.ndarray],
    acc: dict[str, np.ndarray],
    k: int,
) -> Any:
    """Set frame ``k`` positions and speeds, realise velocity; return ``udot``."""
    coord_set = free.getCoordinateSet()
    for name in mob:
        c = coord_set.get(name)
        c.setValue(state, float(coords[name][k]), False)
        c.setSpeedValue(state, float(vel[name][k]))
    udot = import_opensim().Vector(state.getNU(), 0.0)
    for name, index in mob.items():
        udot.set(index, float(acc[name][k]))
    free.realizeVelocity(state)
    return udot


@dataclass(frozen=True)
class _FrameContext:
    """Solver and sole-point geometry shared by every frame of one estimate."""

    solver: Any
    point_positions: Any
    root_idx: list[int]
    root_coords: list[Any]
    feet: tuple[str, ...]


def _frame_context(
    free: Any, mob: dict[str, int], pts: tuple[ContactPoint, ...]
) -> _FrameContext:
    """Build the per-estimate solver and sole-point position function."""
    osim = import_opensim()
    bodies = [free.getBodySet().get(p.body) for p in pts]
    locals_ = [osim.Vec3(*p.local) for p in pts]

    def point_positions(st: Any) -> np.ndarray:
        free.realizePosition(st)
        return np.array(
            [
                b.findStationLocationInGround(st, loc).to_numpy()
                for b, loc in zip(bodies, locals_, strict=True)
            ]
        )

    return _FrameContext(
        solver=osim.InverseDynamicsSolver(free),
        point_positions=point_positions,
        root_idx=[mob[c] for c in ROOT_COORDINATES],
        root_coords=[free.getCoordinateSet().get(c) for c in ROOT_COORDINATES],
        feet=tuple(p.foot for p in pts),
    )


def estimate_ground_reactions(
    model: Any,
    times: np.ndarray,
    coords: dict[str, np.ndarray],
    points: tuple[ContactPoint, ...] | None = None,
    *,
    settings: GroundReactionSettings | None = None,
) -> dict[str, Any]:
    """Estimate point ground-reaction forces from prescribed kinematics.

    Args:
        model: musculoskeletal model (initialised).
        times: ``(N,)`` uniformly sampled, smooth kinematics.
        coords: ``{coordinate: (N,)}`` values (rad / m) for every coordinate.
        points: sole points (default heel/ball of both feet).
        settings: friction, contact tolerance, ridge, external-load and
            temporal/equality weights; defaults to ``GroundReactionSettings()``.
            With ``keep_external`` the ``ExternalForce`` elements already in
            ``model`` stay applied and the state time is set per frame.

    Returns:
        dict with ``forces (N, P, 3)``, ``spins (N, P)``, ``points_world (N, P, 3)``, ``floor_y``,
        ``residual_norm (N,)``, ``required (N, 6)``, ``active (N, P)``.
    """
    cfg = GroundReactionSettings() if settings is None else settings
    if not isinstance(cfg, GroundReactionSettings):
        raise PreconditionError(
            "settings must be a GroundReactionSettings", type(cfg).__name__
        )
    import_opensim()
    pts = points or default_contact_points()
    n = len(times)
    require(n > 12, "need at least 13 frames")
    free = _force_free_copy(model, keep_external=cfg.keep_external)
    state = free.initSystem()
    names = [c.getName() for c in free.getCoordinateSet()]
    require(all(k in coords for k in names), "coords must cover every model coordinate")
    mob = _mobility_indices(free, state, names)
    dt = float(np.mean(np.diff(times)))
    vel = {k: np.gradient(v, dt) for k, v in coords.items()}
    acc = {k: np.gradient(v, dt) for k, v in vel.items()}
    ctx = _frame_context(free, mob, pts)
    forces = np.zeros((n, len(pts), 3))
    spins = np.zeros((n, len(pts)))
    world = np.zeros((n, len(pts), 3))
    required = np.zeros((n, 6))
    resid = np.zeros(n)
    for k in range(n):
        state.setTime(float(times[k]))
        udot = _set_frame(free, state, mob, coords, vel, acc, k)
        tau = ctx.solver.solve(state, udot).to_numpy()
        required[k] = tau[ctx.root_idx]
        base = ctx.point_positions(state)
        world[k] = base
        jac = _root_jacobian(ctx.root_coords, state, ctx.point_positions, len(pts))
        spin_gen = _spin_generalised(free, ctx.root_coords, state)
        active = base[:, 1] <= base[:, 1].min() + cfg.height_tol_m
        forces[k], spins[k], resid[k] = solve_contact_forces(
            required[k],
            jac,
            active,
            feet=ctx.feet,
            spin_generalised=spin_gen,
            mu=cfg.mu,
            ridge=cfg.ridge,
            temporal=cfg.temporal(forces[k - 1] if k > 0 else None),
        )
    floor_y = float(np.min(world[:, :, 1]))
    act = world[:, :, 1] <= floor_y + cfg.height_tol_m
    return {
        "forces": forces,
        "spins": spins,
        "points_world": world,
        "floor_y": floor_y,
        "residual_norm": resid,
        "required": required,
        "active": act,
        "points": pts,
    }


def write_external_loads(
    directory: str | Path,
    times: np.ndarray,
    forces: np.ndarray,
    points: tuple[ContactPoint, ...],
    stem: str = "grf_estimated",
    spins: np.ndarray | None = None,
    torques: np.ndarray | None = None,
) -> Path:
    """Write ``<stem>.sto`` and ``<stem>.xml`` (ExternalLoads); return the XML path.

    ``torques`` ``(n, P, 3)`` gives a full ground-frame torque per point and
    takes precedence over ``spins`` (vertical torque only).
    """
    osim = import_opensim()
    require(forces.shape[:2] == (len(times), len(points)), "forces/points mismatch")
    if torques is not None:
        require(torques.shape == forces.shape, "torques/forces mismatch")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    cols: dict[str, np.ndarray] = {}
    loads = osim.ExternalLoads()
    sto = out / f"{stem}.sto"
    for j, pt in enumerate(points):
        tag = f"{pt.name}"
        for ax, comp in zip("xyz", range(3), strict=True):
            cols[f"{tag}_force_v{ax}"] = forces[:, j, comp]
        for ax, val in zip("xyz", pt.local, strict=True):
            cols[f"{tag}_point_p{ax}"] = np.full(len(times), float(val))
        if torques is not None:
            tq = torques[:, j, :]
        else:
            tq = np.zeros((len(times), 3))
            if spins is not None:
                tq[:, 1] = spins[:, j]
        for ax, comp in zip("xyz", range(3), strict=True):
            cols[f"{tag}_torque_{ax}"] = tq[:, comp]
        ef = osim.ExternalForce()
        ef.set_torque_identifier(f"{tag}_torque_")
        ef.setName(tag)
        ef.set_applied_to_body(pt.body)
        ef.set_force_expressed_in_body("ground")
        ef.set_point_expressed_in_body(pt.body)
        ef.set_force_identifier(f"{tag}_force_v")
        ef.set_point_identifier(f"{tag}_point_p")
        loads.cloneAndAppend(ef)
    write_sto(sto, times, cols)
    loads.setDataFileName(str(sto.resolve()))
    xml = out / f"{stem}.xml"
    loads.printToXML(str(xml))
    return xml
