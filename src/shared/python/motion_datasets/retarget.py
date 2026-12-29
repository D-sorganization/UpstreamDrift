"""Two-stage MuJoCo retargeter for canonical swings (Motion Datasets 4/5, #16463).

Maps named keypoints onto named sites of a MuJoCo model with a free root.
Stage 1: weighted Umeyama fit of the address-frame keypoints to the sites at
``qpos0`` gives subject scale and address root pose (address posture assumed
near the reference posture; scaling about the origin keeps the ground at z=0).
Stage 2: per frame, confidence-weighted damped Gauss-Newton on ``mj_jacSite``
Jacobians, warm-started. ADR-0059: the trunk is coupled by default, per ISB
axis ``thoracic = ratio * lumbar`` (Bruno 2015), exactly, in reduced
coordinates; ``RetargetOptions(trunk_coupling=None)`` frees it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import mujoco
import numpy as np

from src.shared.python.contracts import ensure, require
from src.shared.python.motion_datasets.canonical import (
    CanonicalSwingTrajectory,
    has_bool_or_string_element,
)
from src.shared.python.motion_matching.full_body_migration import RegionalPrior
from src.shared.python.motion_matching.full_body_v2_coupling import (
    trunk_coupling_ratios,
)

_MIN_KEYPOINTS = 3
_SCALAR_JOINTS = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)


def default_trunk_coupling() -> dict[str, float]:
    """ADR-0059 thoracic-per-lumbar ratio by axis stem (Bruno 2015 prior)."""
    return trunk_coupling_ratios(RegionalPrior.from_coupling_law())


@dataclass(frozen=True)
class RetargetOptions:
    """Solver settings; ``trunk_coupling=None`` frees the six trunk angles."""

    trunk_coupling: Mapping[str, float] | None = field(
        default_factory=default_trunk_coupling
    )
    max_iterations: int = 50
    damping: float = 1e-6
    tolerance_m: float = 1e-9

    def __post_init__(self) -> None:
        require(self.max_iterations >= 1, "max_iterations must be >= 1")
        require(self.damping > 0.0, "damping must be positive")
        require(self.tolerance_m > 0.0, "tolerance_m must be positive")
        if self.trunk_coupling is not None:
            ratios = list(self.trunk_coupling.values())
            require(
                bool(ratios) and all(np.isfinite(r) and r > 0.0 for r in ratios),
                "trunk coupling needs >= 1 finite positive ratio (None to disable)",
            )


@dataclass(frozen=True)
class StageOneAlignment:
    """Subject-to-model scale and the free-root pose at address."""

    scale: float
    root_pos_m: np.ndarray
    root_quat: np.ndarray


@dataclass(frozen=True, eq=False)
class RetargetResult:
    """Retargeted joint trajectory and the site fit behind it."""

    keypoint_names: tuple[str, ...]
    qpos: np.ndarray
    target_positions_m: np.ndarray
    site_positions_m: np.ndarray
    weights: np.ndarray
    stage_one: StageOneAlignment
    trunk_coupling: Mapping[str, float] | None

    @property
    def overall_rmse_m(self) -> float:
        """RMSE in metres over every positive-weight sample.

        Per-site and DTW-aligned scores: ``dtw_comparison.compare_motion_matched``.
        """
        error = self.site_positions_m - self.target_positions_m
        return float(np.sqrt(np.mean(np.sum(error**2, axis=-1)[self.weights > 0.0])))


@dataclass(frozen=True, eq=False)
class _Selection:
    """Mapped keypoints in ``site_map`` order, with their sites and weights."""

    names: tuple[str, ...]
    site_ids: np.ndarray
    positions_m: np.ndarray
    weights: np.ndarray

    @classmethod
    def resolve(
        cls,
        model: mujoco.MjModel,
        swing: CanonicalSwingTrajectory,
        site_map: Mapping[str, str],
        keypoint_weights: np.ndarray | None = None,
    ) -> _Selection:
        """Resolve mapped MuJoCo sites to ids, positions and weights.

        Preconditions: ``site_map`` has at least the minimum keypoint count
        and every mapped site and marker exists in ``model`` and ``swing``.
        """
        require(
            len(site_map) >= _MIN_KEYPOINTS,
            f"site_map needs at least {_MIN_KEYPOINTS} keypoints, got {len(site_map)}",
        )
        require(
            model.njnt > 0 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE,
            "model root joint must be a free joint",
        )
        keypoints, names = swing.keypoints, tuple(site_map)
        missing = sorted(set(names) - set(keypoints.names))
        require(not missing, f"keypoint(s) {missing} not in the trajectory")
        site = mujoco.mjtObj.mjOBJ_SITE
        ids = np.array([mujoco.mj_name2id(model, site, site_map[n]) for n in names])
        unknown = sorted(site_map[n] for n, i in zip(names, ids, strict=True) if i < 0)
        require(not unknown, f"site(s) {unknown} not in the model")
        cols = [keypoints.names.index(n) for n in names]
        positions, conf = keypoints.positions_m[:, cols], keypoints.confidence
        weights = np.ones(positions.shape[:2]) if conf is None else conf[:, cols]
        if keypoint_weights is not None:
            weights = _validated_keypoint_weights(
                keypoint_weights,
                (int(positions.shape[0]), int(positions.shape[1])),
            )
        return cls(names, ids, positions, weights)


def _validated_keypoint_weights(
    keypoint_weights: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Validate ``(T, len(site_map))`` weights; return a private float64 copy.

    Columns are in ``site_map`` order, the only accepted order: a second one
    could not be told apart when the column counts match. Any other shape and
    bool/string/non-finite/negative values fail the precondition.
    """
    require(
        not has_bool_or_string_element(keypoint_weights),
        "keypoint_weights must be numeric, got a bool/string element",
    )
    raw = np.asarray(keypoint_weights)
    require(
        raw.dtype != bool and raw.dtype.kind not in "USO",
        "keypoint_weights must be numeric",
    )
    require(
        raw.shape == shape,
        f"keypoint_weights shape {raw.shape} != {shape}: expected (frames, "
        "len(site_map)) with columns in site_map order",
    )
    weights = np.array(raw, dtype=np.float64, copy=True)
    require(bool(np.all(np.isfinite(weights))), "keypoint_weights must be finite")
    require(bool(np.all(weights >= 0.0)), "keypoint_weights must be >= 0")
    return weights


def _similarity(
    src: np.ndarray, dst: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Weighted Umeyama fit ``dst ~= s R src + t``; returns ``(s, R, t)``."""
    require(
        int(np.count_nonzero(weights > 0.0)) >= _MIN_KEYPOINTS,
        f"stage 1 needs at least {_MIN_KEYPOINTS} keypoints with positive confidence",
    )
    w = weights / weights.sum()
    mu_src, mu_dst = w @ src, w @ dst
    src_c, dst_c = src - mu_src, dst - mu_dst
    u, sigma, vt = np.linalg.svd((dst_c * w[:, None]).T @ src_c)
    require(sigma[1] > 1e-9 * sigma[0], "stage 1 keypoints are collinear")
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt)) or 1.0])
    rotation = u @ d @ vt
    scale = float(np.trace(np.diag(sigma) @ d) / (w @ np.sum(src_c**2, axis=1)))
    ensure(np.isfinite(scale) and scale > 0.0, "stage 1 scale must be positive")
    return scale, rotation, mu_dst - scale * rotation @ mu_src


def _align(
    model: mujoco.MjModel, swing: CanonicalSwingTrajectory, sel: _Selection
) -> StageOneAlignment:
    time_s = swing.keypoints.time_s
    frame = int(np.argmin(np.abs(time_s - swing.events.address_s)))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    scale, rotation, offset = _similarity(
        sel.positions_m[frame], data.site_xpos[sel.site_ids], sel.weights[frame]
    )
    # dst = s R src + t  =>  s src = R^T (dst - t): rotate and shift the root.
    root_rot0, root_quat = np.empty(9), np.empty(4)
    mujoco.mju_quat2Mat(root_rot0, model.qpos0[3:7])
    mujoco.mju_mat2Quat(root_quat, (rotation.T @ root_rot0.reshape(3, 3)).ravel())
    return StageOneAlignment(scale, rotation.T @ (model.qpos0[:3] - offset), root_quat)


@dataclass(frozen=True, eq=False)
class _ReducedCoordinates:
    """Velocity map ``dq = basis @ dr`` (thoracic dofs follow lumbar) and limits."""

    basis: np.ndarray
    pairs: tuple[tuple[int, int, float], ...]
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def build(
        cls, model: mujoco.MjModel, coupling: Mapping[str, float] | None
    ) -> _ReducedCoordinates:
        """Build scalar joint limits and ADR-0059 coupled-trunk pairs.

        Postcondition: ``lower <= upper`` elementwise over ``model.nq``.
        """
        lower, upper = np.full(model.nq, -np.inf), np.full(model.nq, np.inf)
        for j in np.flatnonzero(model.jnt_limited):
            if model.jnt_type[j] in _SCALAR_JOINTS:
                adr = model.jnt_qposadr[j]
                lower[adr], upper[adr] = model.jnt_range[j]
        pairs, followers, joint = [], {}, mujoco.mjtObj.mjOBJ_JOINT
        for stem, ratio in (coupling or {}).items():
            names = (f"lumbar_{stem}", f"thoracic_{stem}")
            ids = [mujoco.mj_name2id(model, joint, n) for n in names]
            require(
                min(ids) >= 0
                and all(model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE for i in ids),
                f"trunk coupling needs hinges {names[0]} and {names[1]}",
            )
            lumbar, thoracic = (int(model.jnt_qposadr[i]) for i in ids)
            lower[lumbar] = max(lower[lumbar], lower[thoracic] / ratio)
            upper[lumbar] = min(upper[lumbar], upper[thoracic] / ratio)
            require(
                lower[lumbar] <= upper[lumbar],
                f"infeasible coupled trunk limits for {names[0]}/{names[1]}: "
                f"[{lower[lumbar]}, {upper[lumbar]}] is empty",
            )
            pairs.append((lumbar, thoracic, float(ratio)))
            leader, follower = (int(model.jnt_dofadr[i]) for i in ids)
            followers[follower] = (leader, ratio)
        kept = [dof for dof in range(model.nv) if dof not in followers]
        basis = np.zeros((model.nv, len(kept)))
        basis[kept, np.arange(len(kept))] = 1.0
        for dof, (leader, ratio) in followers.items():
            basis[dof, kept.index(leader)] = ratio
        ensure(bool(np.all(lower <= upper)), "joint limits must satisfy lower <= upper")
        return cls(basis, tuple(pairs), lower, upper)

    def project(self, qpos: np.ndarray) -> None:
        """Clamp to joint limits, then impose the coupling exactly (in place)."""
        np.clip(qpos, self.lower, self.upper, out=qpos)
        lo, hi = self.lower, self.upper
        for lumbar, thoracic, ratio in self.pairs:
            # ratio * (bound / ratio) can round one ulp past bound: re-clip.
            qpos[thoracic] = np.clip(ratio * qpos[lumbar], lo[thoracic], hi[thoracic])


@dataclass(frozen=True, eq=False)
class _FrameSolver:
    """Stage 2: damped Gauss-Newton site IK in the reduced coordinates."""

    model: mujoco.MjModel
    data: mujoco.MjData
    site_ids: np.ndarray
    reduced: _ReducedCoordinates
    options: RetargetOptions

    def solve(
        self, qpos: np.ndarray, target: np.ndarray, weights: np.ndarray
    ) -> np.ndarray:
        """Refine ``qpos`` in place towards ``target``; return the fitted sites."""
        model, data, basis = self.model, self.data, self.reduced.basis
        sqrt_w: np.ndarray = np.repeat(np.sqrt(np.clip(weights, 0.0, None)), 3)
        jacobian, jacp = np.empty((sqrt_w.size, model.nv)), np.empty((3, model.nv))
        damping = self.options.damping * np.eye(basis.shape[1])
        for _ in range(self.options.max_iterations):
            data.qpos[:] = qpos
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            residual = sqrt_w * (target - data.site_xpos[self.site_ids]).ravel()
            if np.sqrt(np.mean(residual**2)) < self.options.tolerance_m:
                break
            for k, site in enumerate(self.site_ids):
                mujoco.mj_jacSite(model, data, jacp, None, int(site))
                jacobian[3 * k : 3 * k + 3] = jacp
            j_red = (sqrt_w[:, None] * jacobian) @ basis
            step = np.linalg.solve(j_red.T @ j_red + damping, j_red.T @ residual)
            mujoco.mj_integratePos(model, qpos, basis @ step, 1.0)
            self.reduced.project(qpos)
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        return data.site_xpos[self.site_ids].copy()


def retarget_two_stage(
    model: mujoco.MjModel,
    trajectory: CanonicalSwingTrajectory,
    site_map: Mapping[str, str],
    *,
    options: RetargetOptions | None = None,
    keypoint_weights: np.ndarray | None = None,
) -> RetargetResult:
    """Retarget ``trajectory`` onto ``model`` via ``site_map`` (keypoint -> site).

    ``keypoint_weights`` optionally replaces the trajectory confidence with
    finite, non-negative weights of shape ``(frames, len(site_map))``. Columns
    follow ``site_map`` iteration order, not trajectory keypoint order.

    Preconditions (``PreconditionError``): free-joint model root; >= 3
    ``site_map`` entries naming trajectory keypoints and model sites, >= 3
    non-collinear with positive address confidence; with coupling on,
    ``lumbar_<axis>``/``thoracic_<axis>`` hinges for every coupled axis, with
    a non-empty lumbar range intersected with ``thoracic_range / ratio``.
    Postconditions: finite ``(T, nq)`` qpos, thoracic = ratio * lumbar exactly.
    """
    options = options or RetargetOptions()
    sel = _Selection.resolve(model, trajectory, site_map, keypoint_weights)
    reduced = _ReducedCoordinates.build(model, options.trunk_coupling)
    alignment = _align(model, trajectory, sel)
    targets = alignment.scale * sel.positions_m
    solver = _FrameSolver(model, mujoco.MjData(model), sel.site_ids, reduced, options)
    qpos = model.qpos0.copy()
    qpos[:3], qpos[3:7] = alignment.root_pos_m, alignment.root_quat
    reduced.project(qpos)
    qpos_out, sites_out = np.empty((targets.shape[0], model.nq)), np.empty_like(targets)
    for frame in range(targets.shape[0]):
        sites_out[frame] = solver.solve(qpos, targets[frame], sel.weights[frame])
        qpos_out[frame] = qpos
    ensure(bool(np.all(np.isfinite(qpos_out))), "retargeted qpos must be finite")
    coupling = options.trunk_coupling
    return RetargetResult(
        keypoint_names=sel.names,
        qpos=qpos_out,
        target_positions_m=targets,
        site_positions_m=sites_out,
        weights=sel.weights,
        stage_one=alignment,
        trunk_coupling=None if coupling is None else dict(coupling),
    )
