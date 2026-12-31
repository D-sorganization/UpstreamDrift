"""WP-2 keypoint-to-IK solver seam and rigid bone-length validator (#16390).

Permissive Apache-2.0/COCO-clean 2-D/3-D body-plus-club keypoints -> MuJoCo-
style ``qpos`` rows (z_up_rh, float64), no SMPL/SMPL-X: ``[0:3]`` root
translation, ``[3:7]`` scalar-first unit quaternion, ``[7:13]`` ADR 0059
coupled trunk coordinates (``V2_TRUNK`` order), ``[13:16]`` trunk drivers,
``[16:24]`` shoulder balls + elbows, ``[24:30]`` club shaft/hosel balls, all
angles bounded at +-pi (trunk ROM is soft per ``HARD_RANGE_POLICY`` #13173).
FK places each child exactly ``L0`` along a rotated canonical direction, so
bone rigidity is structural. Staged (core anchors, then appendicular) damped
trust-region Gauss-Newton minimises ``w=c**2``-weighted positional (D=3) or
cheirality-gated pinhole-reprojection (D=2) residuals plus ``lambda*||dq||^2``;
quarantined (below ``min_conf``, 0.50 core floor, or NaN) landmarks never pull
the root pose. Guards are explicit ``if ... raise`` (DBC-IKS-01..05 typed
errors) surviving ``python -O``; DBC-IKS-06 postconditions recompute rigidity,
unit quaternions, coupling and bounds, and a forged solution cannot pass.
2-D input needs world->camera extrinsics ``[R|t]`` so qpos stays ``z_up_rh``.
The root is solved from several yaw starts, and a frame whose weighted RMS stays
above the gate raises instead of returning a wrong pose.
Outputs badge ``model_scenario`` (ADR 0041): an IK seed, not a measurement.
Callers' buffers are never mutated.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from src.motion_capture.markerless_output_contract import MODEL_SCENARIO
from src.shared.python.motion_matching.full_body_migration import RegionalPrior
from src.shared.python.motion_matching.full_body_schema import ISB_SPINE_AXES
from src.shared.python.motion_matching.full_body_v2 import V2_TRUNK

from .acquisition_receipt import restricted_token_hits

Array: TypeAlias = npt.NDArray[np.float64]
WP2_TIER = "wp2_l4_monocular_seed"
COUPLING_LAW_ID = "bruno2015_regional"
NVARS, NQ, CORE_MIN_CONF = 23, 30, 0.50
MIN_BONE_LEN_M, MAX_BONE_LEN_M = 1e-6, 1.30
MAX_ROOT_REACH_M, MIN_CHEIRALITY_Z_M = 2.50, 0.20
MAX_BONE_DRIFT_M, MAX_QUAT_NORM_ERR, COUPLING_TOL = 1e-9, 1e-12, 1e-12
LAMBDA_REG, NFEV, DEFAULT_MIN_CONF = 1e-3, 300, 0.25
MAX_FIT_RMS_M, MAX_FIT_RMS_PX, ROTATION_TOL = 0.10, 30.0, 1e-6
ROOT_YAW_STARTS = (0.0, math.pi / 2, math.pi, -math.pi / 2)
# fmt: off
_EDGE_DEFS: dict[str, tuple[str, tuple[float, float, float]]] = {
    "left_hip": ("pelvis", (0.0, 1.0, 0.0)), "right_hip": ("pelvis", (0.0, -1.0, 0.0)),
    "spine": ("pelvis", (0.0, 0.0, 1.0)), "thorax": ("spine", (0.0, 0.0, 1.0)),
    "left_shoulder": ("thorax", (0.0, 1.0, 0.0)), "right_shoulder": ("thorax", (0.0, -1.0, 0.0)),
    "left_elbow": ("left_shoulder", (0.6, 0.0, -0.8)), "left_wrist": ("left_elbow", (0.16, -0.10, -0.18)),
    "right_elbow": ("right_shoulder", (0.6, 0.0, -0.8)), "right_wrist": ("right_elbow", (0.16, 0.10, -0.18)),
    "club_shaft": ("left_wrist", (0.6, 0.0, -0.8)), "club_hosel": ("club_shaft", (0.6, 0.0, -0.8)),
}
# fmt: on
REQUIRED_JOINTS: tuple[str, ...] = ("pelvis", *_EDGE_DEFS)
CORE_ANCHORS: frozenset[str] = frozenset(REQUIRED_JOINTS[:7])
IS_CORE = np.array([n in CORE_ANCHORS for n in REQUIRED_JOINTS])
_IDX = {name: i for i, name in enumerate(REQUIRED_JOINTS)}
_BND_LO, _BND_HI = np.full(NVARS, -math.pi), np.full(NVARS, math.pi)
_BND_LO[:3], _BND_HI[:3] = -20.0, 20.0
_BND_LO[5], _BND_HI[5] = -2.0 * math.pi, 2.0 * math.pi  # root yaw: no seam at pi


class KeypointIkSolverContractError(ValueError):
    """Base for WP-2 keypoint-to-IK contract violations (DBC-IKS-01..06)."""


# fmt: off
class NumericHygieneContractError(KeypointIkSolverContractError): ...
class ConfidenceDomainContractError(KeypointIkSolverContractError): ...
class TopologyShapeContractError(KeypointIkSolverContractError): ...
class DegenerateBoneContractError(KeypointIkSolverContractError): ...
class RestrictedProvenanceError(KeypointIkSolverContractError): ...
class BoneLengthInvarianceError(KeypointIkSolverContractError): ...
class CoupledTrunkContractError(KeypointIkSolverContractError): ...
class FitConvergenceError(KeypointIkSolverContractError): ...
# fmt: on


@dataclass(frozen=True)
class BoneSegmentConstraint:
    """One rigid parent->child distance invariant; validated on use."""

    segment_name: str
    parent_joint: str
    child_joint: str
    length_m: float


@dataclass(frozen=True)
class KeypointIkSolverInput:
    """Raw solver payload; buffers are validated in the require phase."""

    keypoints: npt.ArrayLike
    confidence: npt.ArrayLike
    joint_names: tuple[str, ...]
    bone_constraints: tuple[BoneSegmentConstraint, ...]
    camera_intrinsics_px: npt.ArrayLike | None
    source_model_id: str
    tier: str = WP2_TIER
    camera_extrinsics: npt.ArrayLike | None = None  # (3, 4) world->camera [R|t]


@dataclass(frozen=True)
class KeypointIkSolution:
    """Read-only solution; qpos rows follow the module ``[0:30]`` layout."""

    qpos: Array
    fk_positions_m: Array
    active_mask: npt.NDArray[np.bool_]
    max_bone_drift_m: float
    weighted_rms_residual: float
    provenance_badge: str
    receipt_sha256: str


_Cons = tuple[BoneSegmentConstraint, ...]
_Parsed = tuple[tuple[str, ...], Array, Array, int, Array, Array, _Cons, Array, Array]
_BOOLS, _NUMS = (bool, np.bool_), (int, float, np.number)


def _real(raw: object, name: str, err: type[KeypointIkSolverContractError]) -> float:
    if isinstance(raw, _BOOLS) or not isinstance(raw, _NUMS):
        raise err(f"{name} must be a real non-boolean number")
    value = float(raw)
    if not math.isfinite(value):
        raise err(f"{name} must be finite")
    return value


def _kind_ok(raw: np.ndarray, name: str) -> None:
    if raw.dtype.kind in {"b", "O", "c", "U", "S"}:
        raise NumericHygieneContractError(f"{name} dtype kind rejected pre-coercion")


def _coupling() -> Array:
    """ADR 0059 ``(6, 3)`` trunk matrix from the bruno2015 regional shares."""
    prior = RegionalPrior.from_coupling_law(COUPLING_LAW_ID)
    mat = np.zeros((len(V2_TRUNK.coordinates), len(ISB_SPINE_AXES)))
    for k, cname in enumerate(V2_TRUNK.coordinates):
        axis, _sign = V2_TRUNK.isb_axis(cname)
        share = float(prior.lumbar_share[axis])
        # fmt: off
        mat[k, ISB_SPINE_AXES.index(axis)] = share if cname.startswith("lumbar_") else 1.0 - share
        # fmt: on
    if float(np.max(np.abs(mat.sum(axis=0) - 1.0))) > COUPLING_TOL:
        raise CoupledTrunkContractError("ADR 0059 coupling columns must sum to 1.0")
    return mat


ADR0059_TRUNK_COUPLING = _coupling()
ADR0059_TRUNK_COUPLING.flags.writeable = False


def _axis_rot(axis: int, angle: float) -> Array:
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _compose(a: Array) -> Array:
    return _axis_rot(1, a[0]) @ _axis_rot(0, a[1]) @ _axis_rot(2, a[2])


def _quat(e: Array) -> Array:
    """Scalar-first unit quaternion of the Ry(a0) Rx(a1) Rz(a2) euler root."""
    cy, sy = math.cos(e[0] / 2), math.sin(e[0] / 2)
    cx, sx = math.cos(e[1] / 2), math.sin(e[1] / 2)
    cz, sz = math.cos(e[2] / 2), math.sin(e[2] / 2)
    # fmt: off
    q = np.array([cx * cy * cz + sx * sy * sz, cy * cz * sx + sy * cx * sz,
                  sy * cx * cz - cy * sx * sz, cy * cx * sz - sy * cz * sx])
    # fmt: on
    return q if q[0] >= 0.0 else -q


def _fk_frame(x: Array, lengths: dict[str, float]) -> Array:
    r_root = _compose(x[3:6])
    coords = ADR0059_TRUNK_COUPLING @ x[6:9]
    r_lum = r_root @ _compose(coords[:3])
    r_thor = r_lum @ _compose(coords[3:])
    r_arm_l = r_thor @ _compose(x[9:12])
    r_fore_l = r_arm_l @ _axis_rot(1, x[12])
    r_arm_r = r_thor @ _compose(x[13:16])
    r_fore_r = r_arm_r @ _axis_rot(1, x[16])
    r_shaft = r_fore_l @ _compose(x[17:20])
    r_hosel = r_shaft @ _compose(x[20:23])
    rot: tuple[Array, ...] = (r_root, r_root, r_lum, r_thor, r_thor, r_thor)
    rot += (r_arm_l, r_fore_l, r_arm_r, r_fore_r, r_shaft, r_hosel)
    pos = np.zeros((len(REQUIRED_JOINTS), 3))
    pos[0] = x[0:3]
    for row, (child, (parent, u)) in enumerate(_EDGE_DEFS.items(), start=1):
        # fmt: off
        pos[row] = pos[_IDX[parent]] + lengths[child] * (rot[row - 1] @ (np.asarray(u) / np.linalg.norm(u)))
        # fmt: on
    return pos


def _screen_constraints(
    cons_raw: object, names_raw: object
) -> tuple[tuple[str, ...], _Cons]:
    """DBC-IKS-03..05 topology + DBC-IKS-04 bone screening; canonical names."""
    if isinstance(names_raw, (str, bytes)) or not isinstance(names_raw, (tuple, list)):
        raise TopologyShapeContractError("joint_names must be a tuple of str")
    names_in = tuple(names_raw)
    if not names_in or any(not isinstance(n, str) or not n for n in names_in):
        raise TopologyShapeContractError("joint_names must be non-empty str names")
    if len(set(names_in)) != len(names_in):
        raise TopologyShapeContractError("joint_names must be unique")
    if hits := sorted({t for n in names_in for t in restricted_token_hits(n)}):
        raise RestrictedProvenanceError(f"joint names hit restricted tokens {hits}")
    if set(names_in) != set(REQUIRED_JOINTS):
        raise TopologyShapeContractError("joint_names must be the landmark set")
    # fmt: off
    if isinstance(cons_raw, (str, bytes)) or cons_raw is None:
        raise DegenerateBoneContractError("bone_constraints must be a sequence")
    try:
        cons: _Cons = tuple(cons_raw)  # type: ignore[arg-type]
    except TypeError:
        raise DegenerateBoneContractError("bone_constraints must be iterable") from None
    if not cons or any(not isinstance(c, BoneSegmentConstraint) for c in cons):
        raise DegenerateBoneContractError("bone_constraints must hold constraints")
    # fmt: on
    seen: set[str] = set()
    for c in cons:
        # fmt: off
        if c.parent_joint not in names_in or c.child_joint not in names_in:
            raise TopologyShapeContractError(f"unknown joint in bone {c.segment_name!r}")
        if c.parent_joint == c.child_joint or c.child_joint in seen:
            raise DegenerateBoneContractError(f"bad tree entry {c.segment_name!r}")
        edge = _EDGE_DEFS.get(c.child_joint)
        if edge is None or edge[0] != c.parent_joint:
            raise DegenerateBoneContractError(f"{c.segment_name!r} breaks the tree")
        # fmt: on
        seen.add(c.child_joint)
        length = _real(c.length_m, f"{c.segment_name}.len", NumericHygieneContractError)
        if not MIN_BONE_LEN_M < length <= MAX_BONE_LEN_M:
            raise DegenerateBoneContractError(f"{c.segment_name} length out of range")
    if seen != set(_EDGE_DEFS):
        raise DegenerateBoneContractError("bones must cover every canonical segment")
    return names_in, cons


def validate_bone_constraints(
    bone_constraints: object, joint_names: tuple[str, ...]
) -> _Cons:
    """Fail closed unless one valid rigid bone covers each canonical segment."""
    return _screen_constraints(bone_constraints, joint_names)[1]


def _require_intrinsics(kmat_raw: object, d: int) -> Array:
    if kmat_raw is None:
        if d == 2:
            raise TopologyShapeContractError("intrinsics required for 2-D input")
        return np.eye(3)
    raw = np.asarray(kmat_raw)
    _kind_ok(raw, "camera_intrinsics_px")
    if raw.shape != (3, 3):
        raise TopologyShapeContractError("camera_intrinsics_px must be (3, 3)")
    kmat = np.array(raw, dtype=np.float64)
    if not np.all(np.isfinite(kmat)):
        raise NumericHygieneContractError("camera_intrinsics_px must be finite")
    # fmt: off
    if kmat[1, 0] or kmat[2, 0] or kmat[2, 1] or min(kmat[0, 0], kmat[1, 1]) <= 0.0:
        raise TopologyShapeContractError("intrinsics need fx, fy > 0 upper-triangular")
    # fmt: on
    return kmat


def _require_extrinsics(ext_raw: object, d: int) -> Array:
    """World->camera ``[R|t]``; required for 2-D so qpos is never camera-framed."""
    if d == 3:
        if ext_raw is not None:
            raise TopologyShapeContractError("3-D keypoints must already be z_up_rh")
        return np.eye(3, 4)
    if ext_raw is None:
        raise TopologyShapeContractError("extrinsics required for 2-D input")
    raw = np.asarray(ext_raw)
    _kind_ok(raw, "camera_extrinsics")
    if raw.shape != (3, 4):
        raise TopologyShapeContractError("camera_extrinsics must be (3, 4)")
    ext = np.array(raw, dtype=np.float64)
    if not np.all(np.isfinite(ext)):
        raise NumericHygieneContractError("camera_extrinsics must be finite")
    rot = ext[:, :3]
    ortho = np.allclose(rot @ rot.T, np.eye(3), atol=ROTATION_TOL)
    if not ortho or np.linalg.det(rot) <= 0.0:
        raise TopologyShapeContractError("extrinsics rotation must be proper")
    return ext


def _prepare(payload: KeypointIkSolverInput, min_conf: float) -> _Parsed:
    """DBC-IKS-01..05 require phase; returns canonical-order solver state."""
    # fmt: off
    if not isinstance(payload, KeypointIkSolverInput):
        raise KeypointIkSolverContractError("payload must be a KeypointIkSolverInput")
    src = payload.source_model_id
    if not isinstance(src, str) or not src.strip():
        raise RestrictedProvenanceError("source_model_id must be a non-empty str")
    if hits := sorted(restricted_token_hits(src)):
        raise RestrictedProvenanceError(f"source_model_id names restricted {hits}")
    if payload.tier != WP2_TIER:
        raise RestrictedProvenanceError(f"unsupported tier {payload.tier!r}")
    names, cons = _screen_constraints(payload.bone_constraints, payload.joint_names)
    mc = _real(min_conf, "min_conf", NumericHygieneContractError)
    if not 0.0 < mc <= 1.0:
        raise ConfidenceDomainContractError("min_conf must lie in (0, 1]")
    # fmt: on
    kp_raw, conf_raw = np.asarray(payload.keypoints), np.asarray(payload.confidence)
    _kind_ok(kp_raw, "keypoints")
    _kind_ok(conf_raw, "confidence")
    if kp_raw.ndim != 3 or kp_raw.shape[0] < 1 or kp_raw.shape[2] not in (2, 3):
        raise TopologyShapeContractError("keypoints must be (T>=1, J, 2|3)")
    if kp_raw.shape[1] != len(names) or conf_raw.shape != kp_raw.shape[:2]:
        raise TopologyShapeContractError("keypoints/confidence must be (T, J, .)")
    d = int(kp_raw.shape[2])
    kmat = _require_intrinsics(payload.camera_intrinsics_px, d)
    ext = _require_extrinsics(payload.camera_extrinsics, d)
    perm = np.array([names.index(n) for n in REQUIRED_JOINTS])
    kp = np.array(kp_raw[:, perm], dtype=np.float64)
    conf = np.array(conf_raw[:, perm], dtype=np.float64)
    thr = np.where(IS_CORE, max(mc, CORE_MIN_CONF), mc)
    # fmt: off
    if (np.any(np.isinf(kp)) or np.any(np.isinf(conf)) or np.any(np.isnan(conf))
            or np.any(np.isnan(kp).any(-1) & (conf >= thr[None, :]))):
        raise NumericHygieneContractError("non-finite or unmasked-NaN payload")
    if np.any((conf < 0.0) | (conf > 1.0)):
        raise ConfidenceDomainContractError("confidence must lie in [0, 1]")
    if np.any(conf[:, IS_CORE] < max(mc, CORE_MIN_CONF)):
        raise ConfidenceDomainContractError("core anchors need c >= 0.50")
    # fmt: on
    active = (conf >= thr[None, :]) & np.all(np.isfinite(kp), axis=-1)
    w = np.where(active, conf * conf, 0.0)
    pj, cj = np.array([[_IDX[c.parent_joint], _IDX[c.child_joint]] for c in cons]).T
    if d == 3:
        nrm = np.linalg.norm(kp[:, cj] - kp[:, pj], axis=-1)
        reach = np.linalg.norm(kp - kp[:, :1], axis=-1)
        # fmt: off
        if np.any((active[:, pj] & active[:, cj]) & (nrm <= MIN_BONE_LEN_M)):
            raise DegenerateBoneContractError("observed parent-child bone collapsed")
        if np.any(reach[active] > MAX_ROOT_REACH_M):
            raise DegenerateBoneContractError("landmark exceeds the pelvis reach")
        if np.any(np.abs(kp[:, 0]) > _BND_HI[:3]):
            raise TopologyShapeContractError("pelvis outside the +-20 m world volume")
        # fmt: on
    return REQUIRED_JOINTS, kp, conf, d, kmat, ext, cons, active, w


def validate_keypoint_ik_input(
    payload: KeypointIkSolverInput, min_conf: float = DEFAULT_MIN_CONF
) -> None:
    """DBC-IKS-01..05; returns only when every require gate passes."""
    _prepare(payload, min_conf)


def _to_cam(pos: Array, ext: Array) -> Array:
    """Map ``z_up_rh`` world positions into the D=2 camera frame."""
    return pos @ ext[:, :3].T + ext[:, 3]


def _monocular_depth(kp: Array, kmat: Array, lengths: dict[str, float]) -> float:
    """Cheirality-safe start depth from the shoulder span, clamped to bounds."""
    i_l, i_r = _IDX["left_shoulder"], _IDX["right_shoulder"]
    width = kmat[0, 0] * (lengths["left_shoulder"] + lengths["right_shoulder"])
    du = max(abs(float(kp[0, i_l, 0] - kp[0, i_r, 0])), 1e-9)
    return float(np.clip(width / du, 0.5, 12.0))


def _assert_rigid_and_coupled(
    qpos: Array, fk: Array, cons: _Cons, d: int, active: Array, ext: Array
) -> tuple[float, Array]:
    """DBC-IKS-06 checks that need no residual; returns ``(drift, cam)``."""
    pj, cj = np.array([[_IDX[c.parent_joint], _IDX[c.child_joint]] for c in cons]).T
    lens = np.array([float(c.length_m) for c in cons])
    drift = float(np.max(np.abs(np.linalg.norm(fk[:, cj] - fk[:, pj], axis=-1) - lens)))
    qerr = float(np.max(np.abs(np.linalg.norm(qpos[:, 3:7], axis=-1) - 1.0)))
    # fmt: off
    c6 = float(np.max(np.abs(qpos[:, 7:13] - qpos[:, 13:16] @ ADR0059_TRUNK_COUPLING.T)))
    cam = _to_cam(fk, ext)
    # fmt: on
    # fmt: off
    if drift > MAX_BONE_DRIFT_M or qerr > MAX_QUAT_NORM_ERR or np.any(qpos[:, 3] < 0.0):
        raise BoneLengthInvarianceError(f"drift {drift:.3g} m / quat {qerr:.3g}")
    if (c6 > COUPLING_TOL or np.any(np.abs(qpos[:, 9:]) > math.pi)
            or not bool(np.all(np.isfinite(qpos)))):
        raise CoupledTrunkContractError("solved qpos left the bounded coupled set")
    if d == 2 and np.any(cam[active, 2] < MIN_CHEIRALITY_Z_M):
        raise DegenerateBoneContractError("active landmark closer than 0.20 m")
    # fmt: on
    return drift, cam


def _gated_fit_rms(
    proj: Array, kp: Array, active: Array, w: Array, limit: float
) -> float:
    """Raise on any frame above ``limit``; return the pooled weighted RMS."""
    sq = np.sum((proj - kp) ** 2, axis=-1)
    weighted = np.where(active, sq, 0.0) * w
    frame_rms = np.sqrt(np.sum(weighted, axis=1) / np.sum(w, axis=1))
    if np.any(frame_rms > limit):
        worst = int(np.argmax(frame_rms))
        raise FitConvergenceError(f"frame {worst} RMS {frame_rms[worst]:.3g} > {limit}")
    return float(np.sqrt(np.sum(weighted) / np.sum(w)))


def _solution_digest(
    payload: KeypointIkSolverInput,
    names: tuple[str, ...],
    kp: Array,
    conf: Array,
    cons: _Cons,
    kmat: Array,
    ext: Array,
    min_conf: float,
) -> str:
    """Content digest over every solver input and the declared bone table."""
    head = f"{payload.tier}|{payload.source_model_id}|{names}|{kp.shape}"
    digest = hashlib.sha256(head.encode("utf-8"))
    digest.update(np.ascontiguousarray(kp).tobytes())
    digest.update(np.ascontiguousarray(conf).tobytes())
    bones = sorted(
        (c.segment_name, c.parent_joint, c.child_joint, float(c.length_m)) for c in cons
    )
    digest.update(f"|{bones}|{float(min_conf)}".encode())
    digest.update(np.ascontiguousarray(kmat).tobytes())
    digest.update(np.ascontiguousarray(ext).tobytes())
    return digest.hexdigest()


def _read_only(arr: np.ndarray) -> np.ndarray:
    """Return a write-protected copy so callers never mutate solver state."""
    out = np.array(arr, copy=True)
    out.flags.writeable = False
    return out


def solve_keypoint_ik(
    payload: KeypointIkSolverInput, min_conf: float = DEFAULT_MIN_CONF
) -> KeypointIkSolution:
    """Solve the WP-2 seam: permissive keypoints -> rigid coupled qpos.

    Precondition: DBC-IKS-01..05 pass (:func:`validate_keypoint_ik_input`).
    Raises :class:`FitConvergenceError` when a frame's weighted RMS exceeds
    ``0.10 m`` (D=3) or ``30 px`` (D=2).
    Postconditions (DBC-IKS-06): ``max_bone_drift_m <= 1e-9``, unit root
    quaternions with ``q_w >= 0``, ``qpos[7:13] == qpos[13:16] @ C.T`` within
    ``1e-12``, solved angles inside the declared bounds and, for D=2,
    cheirality ``Z >= 0.20 m``; the badge is ``model_scenario``.
    """
    names, kp, conf, d, kmat, ext, cons, active, w = _prepare(payload, min_conf)
    lengths = {c.child_joint: float(c.length_m) for c in cons}
    depth0 = 3.0 if d == 3 else _monocular_depth(kp, kmat, lengths)

    def fit(
        x0: Array, free: npt.NDArray[np.intp], rf: Callable[[Array], Array]
    ) -> Array:
        def obj(y: Array) -> Array:
            v = x0.copy()
            v[free] = y
            return np.concatenate((rf(v), math.sqrt(LAMBDA_REG) * (v - x0)))

        lo, hi = _BND_LO[free], _BND_HI[free]
        out = least_squares(obj, x0[free], bounds=(lo, hi), method="trf", max_nfev=NFEV)
        v = x0.copy()
        v[free] = out.x
        return v

    def resid(obs: Array, sw: Array, v: Array) -> Array:
        pos = _fk_frame(v, lengths)
        if d == 3:
            return np.nan_to_num((pos - obs) * sw[:, None]).ravel()
        cam = _to_cam(pos, ext)
        z = np.where(np.abs(cam[:, 2]) < 1e-3, 1e-3, cam[:, 2])
        uv = (cam @ kmat.T)[:, :2] / z[:, None]
        r = np.clip((uv - obs) * sw[:, None], -1e6, 1e6)
        return np.nan_to_num(r).ravel()

    def solve_frame(obs: Array, sw: Array) -> Array:
        pel = obs[0]
        if d == 2:
            xy = (pel[:2] - kmat[:2, 2]) * depth0 / np.diag(kmat)[:2]
            pel = (np.append(xy, depth0) - ext[:, 3]) @ ext[:, :3]
            pel = np.clip(pel, _BND_LO[:3], _BND_HI[:3])
        core_sw = sw * IS_CORE

        def core_fit(yaw: float) -> Array:
            x0: Array = np.zeros(NVARS)
            x0[0:3], x0[5] = pel, yaw
            return fit(x0, np.arange(0, 9), lambda v: resid(obs, core_sw, v))

        x = min(
            (core_fit(yaw) for yaw in ROOT_YAW_STARTS),
            key=lambda v: float(np.sum(resid(obs, core_sw, v) ** 2)),
        )
        return fit(x, np.arange(9, NVARS), lambda v: resid(obs, sw, v))

    qpos = np.zeros((kp.shape[0], NQ))
    fk = np.zeros((kp.shape[0], len(names), 3))
    for row in range(kp.shape[0]):
        x = solve_frame(kp[row], np.sqrt(w[row]))
        coords = ADR0059_TRUNK_COUPLING @ x[6:9]
        qpos[row] = np.concatenate((x[0:3], _quat(x[3:6]), coords, x[6:9], x[9:]))
        fk[row] = _fk_frame(x, lengths)
    drift, cam = _assert_rigid_and_coupled(qpos, fk, cons, d, active, ext)
    proj = fk if d == 3 else (cam @ kmat.T)[..., :2] / cam[..., 2:3]
    limit = MAX_FIT_RMS_M if d == 3 else MAX_FIT_RMS_PX
    rms = _gated_fit_rms(proj, kp, active, w, limit)
    return KeypointIkSolution(
        _read_only(qpos),
        _read_only(fk),
        _read_only(active),
        drift,
        rms,
        MODEL_SCENARIO,
        _solution_digest(payload, names, kp, conf, cons, kmat, ext, min_conf),
    )
