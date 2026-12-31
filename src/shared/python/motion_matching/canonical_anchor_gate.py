"""E1 Frozen Canonical Anchor & Tolerance Contract (Gate 0, #17921 / Epic #17904).

Locks the canonical best-fit MuJoCo swing replay with anatomical limits OFF so
repeat replays are bit-identical across E2-E4 (reference fidelity is within the
frozen relative bands, not claimed bit-exact), defines deterministic 5-event markers
(address, takeaway, lead_arm_parallel, top, impact), and declares the versioned
banded tolerance schema for ROM- and torque-capped variant artifacts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ensure
from src.shared.python.model_appearance.club_face import (
    IMPACT_BALL_RADIUS_M,
    IMPACT_HEIGHT_TOL_M,
    impact_frame,
    top_of_backswing_index,
)
from src.shared.python.motion_matching.foot_progression import TAKEAWAY_DISPLACEMENT_M

Array = NDArray[np.float64]

CANONICAL_ANCHOR_RELPATH = Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
CANONICAL_ANCHOR_SHA256 = (
    "eaf196ed10e4c8b14c92de3d9b22ae0391570e15b5485517f4b41580d8814159"
)
CANONICAL_SPEC_SHA256 = (
    "66ec06cb306edc45746cbdf8433fc4b13fcff591a3f6894a171b4bf0ed8c550b"
)
CANONICAL_REF_Q_SHA256 = (
    "05517e7e7cce49fab93491634b22ca8f67683ce26a96b191f98ea6041e6032ae"
)
CANONICAL_REF_V_SHA256 = (
    "4ecc9c64d55600f1b9d905bb86f700b5361310b7858cca8714ee1207095b15e0"
)
CANONICAL_EFFORTS_SHA256 = (
    "68d47117358b19749499ba384f07b5959e732601e98a8179a04e9a863633db4e"
)
CANONICAL_ANCHOR_ENGINE = "mujoco"
CANONICAL_ANCHOR_STEPS, CANONICAL_ANCHOR_DT_S = 1650, 0.001
CANONICAL_ANCHOR_NV, CANONICAL_ANCHOR_SUBSTEPS = 47, 8
CANONICAL_REPLAY_REL_TOL_Q = 1e-10
CANONICAL_REPLAY_REL_TOL_V = 1e-8
MAX_JSON_DEPTH = 32
SWING_EVENT_NAMES = ("address", "takeaway", "lead_arm_parallel", "top", "impact")
DEFAULT_REPLAY_CHECKPOINTS = (0, 148, 860, 1103, 1326)
VARIANT_SCHEMA_VERSION = "canonical-anchor-variant/v1"
ALLOWED_CONTROLLER_MODES = (
    "limits_off_anchor",
    "rom_capped",
    "torque_capped",
    "constrained_qp_retuned",
)
_EXPECTED_ARTIFACT_KEYS = frozenset(
    {
        "schema_version",
        "variant_id",
        "controller_mode",
        "limits_enabled",
        "anchor_bundle_sha256",
        "anchor_spec_sha256",
        "output_path",
        "tolerance_profile_id",
        "event_indices",
        "measured_deltas",
        "passed",
        "violations",
        "artifact_sha256",
    }
)
_SLUG_RE = re.compile(r"^[a-zA-Z0-9._-]{3,64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]")
_WINDOWS_RESERVED_RE = re.compile(
    r"^(?:CON|PRN|AUX|NUL|COM[0-9\u00b9\u00b2\u00b3]|LPT[0-9\u00b9\u00b2\u00b3])$",
    re.IGNORECASE,
)
_REPO_ROOT = Path(__file__).resolve().parents[4]


class CanonicalAnchorError(ValueError):
    """Fail-closed error for anchor, swing-event, or tolerance violations."""


class AnchorOverwriteError(CanonicalAnchorError):
    """Raised when a variant path targets or aliases the canonical anchor."""


def _pre(
    cond: bool, msg: str, err: type[CanonicalAnchorError] = CanonicalAnchorError
) -> None:
    if not bool(cond):
        raise err(msg)


def _req_int(name: str, val: Any, lo: int | None = None, hi: int | None = None) -> int:
    _pre(not isinstance(val, (bool, np.bool_)), f"{name}: bool rejected")
    _pre(isinstance(val, (int, np.integer)), f"{name}: int required")
    out = int(val)
    _pre(lo is None or out >= lo, f"{name}: must be >= {lo}")
    _pre(hi is None or out <= hi, f"{name}: must be <= {hi}")
    return out


def _req_float(
    name: str, val: Any, min_val: float | None = None, *, pos: bool = False
) -> float:
    _pre(not isinstance(val, (bool, np.bool_)), f"{name}: bool rejected")
    _pre(isinstance(val, (int, float, np.number)), f"{name}: numeric required")
    try:
        out = float(val)
    except OverflowError as exc:
        raise CanonicalAnchorError(f"{name}: float overflow rejected") from exc
    _pre(math.isfinite(out), f"{name}: NaN/Inf rejected")
    _pre(not pos or out > 0.0, f"{name}: must be > 0")
    _pre(min_val is None or out >= min_val, f"{name}: must be >= {min_val}")
    return out


def _req_str(name: str, val: Any) -> str:
    _pre(isinstance(val, str) and bool(val.strip()), f"{name}: non-empty str required")
    return str(val)


def _prescan_numeric_sequence(
    name: str, raw: Any, *, max_depth: int = MAX_JSON_DEPTH
) -> None:
    """Iteratively reject bools, cycles, non-numerics, and float overflow before upcast."""
    stack: list[tuple[Any, int, bool]] = [(raw, 0, True)]
    active: set[int] = set()
    while stack:
        node, depth, entering = stack.pop()
        if not entering:
            active.discard(id(node))
            continue
        if isinstance(node, np.ndarray):
            _pre(node.dtype.kind in "fiu", f"{name}: numeric array required")
            continue
        if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
            node_id = id(node)
            _pre(node_id not in active, f"{name}: cyclic sequence rejected")
            _pre(depth < max_depth, f"{name}: max nesting depth {max_depth} exceeded")
            active.add(node_id)
            stack.append((node, depth, False))
            for item in node:
                stack.append((item, depth + 1, True))
            continue
        _pre(not isinstance(node, (bool, np.bool_)), f"{name}: bool element rejected")
        _pre(
            isinstance(node, (int, float, np.number)),
            f"{name}: numeric element required",
        )
        try:
            fval = float(node)
        except OverflowError as exc:
            raise CanonicalAnchorError(f"{name}: float overflow rejected") from exc
        _pre(math.isfinite(fval), f"{name}: NaN/Inf rejected")


def _req_array(
    name: str, raw: Any, ndim: int | None = None, cols: int | None = None
) -> Array:
    _pre(
        not isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping)),
        f"{name}: array required",
    )
    if isinstance(raw, np.ndarray):
        _pre(raw.dtype.kind in "fiu", f"{name}: numeric array required")
        arr = raw
    else:
        _pre(isinstance(raw, Sequence), f"{name}: sequence or ndarray required")
        _prescan_numeric_sequence(name, raw)
        try:
            arr = np.asarray(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CanonicalAnchorError(f"{name}: invalid array: {exc}") from exc
    _pre(arr.dtype.kind in "fiu", f"{name}: numeric array required")
    _pre(arr.size > 0 and bool(np.all(np.isfinite(arr))), f"{name}: finite non-empty")
    _pre(ndim is None or arr.ndim == ndim, f"{name}: ndim must be {ndim}")
    _pre(cols is None or arr.shape[-1] == cols, f"{name}: last dim must be {cols}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _arrays_bit_identical(a: Array, b: Array) -> bool:
    """Return True iff two float64 arrays match in shape, values, and IEEE-754 signbits."""
    a_le = np.ascontiguousarray(a, dtype="<f8")
    b_le = np.ascontiguousarray(b, dtype="<f8")
    return (
        a_le.shape == b_le.shape
        and bool(np.array_equal(a_le, b_le))
        and bool(np.array_equal(np.signbit(a_le), np.signbit(b_le)))
    )


def _validate_json_value(value: Any, *, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Iteratively validate JSON-safe structure (cycles, depth, keys, finite floats)."""
    stack: list[tuple[Any, int, bool]] = [(value, 0, True)]
    active: set[int] = set()
    while stack:
        node, depth, entering = stack.pop()
        if not entering:
            active.discard(id(node))
            continue
        if isinstance(node, Mapping):
            node_id = id(node)
            _pre(node_id not in active, "cyclic mapping rejected")
            _pre(depth < max_depth, f"JSON nesting depth exceeds {max_depth}")
            active.add(node_id)
            stack.append((node, depth, False))
            for k, v in node.items():
                _pre(isinstance(k, str), "JSON object keys must be strings")
                stack.append((v, depth + 1, True))
            continue
        if isinstance(node, (list, tuple)):
            node_id = id(node)
            _pre(node_id not in active, "cyclic sequence rejected")
            _pre(depth < max_depth, f"JSON nesting depth exceeds {max_depth}")
            active.add(node_id)
            stack.append((node, depth, False))
            for item in node:
                stack.append((item, depth + 1, True))
            continue
        if node is None or isinstance(node, (bool, str)):
            continue
        if isinstance(node, (int, np.integer)) and not isinstance(node, np.bool_):
            continue
        if isinstance(node, (float, np.floating)):
            _pre(math.isfinite(float(node)), "non-finite float in JSON payload")
            continue
        raise CanonicalAnchorError(
            f"unsupported JSON value type: {type(node).__name__}"
        )


def _anchor_path(path: Path | str | None = None) -> Path:
    if path is None:
        return _REPO_ROOT / CANONICAL_ANCHOR_RELPATH
    _pre(isinstance(path, (Path, str)), "anchor_path must be Path or str")
    raw = str(path)
    _pre(bool(raw.strip()) and "\x00" not in raw, "anchor_path invalid")
    return Path(raw)


def array_sha256(raw: Any) -> str:
    """Canonical little-endian float64 SHA-256 hex digest preserving IEEE-754 signbits."""
    raw_f8 = np.ascontiguousarray(_req_array("array", raw), dtype="<f8")
    return hashlib.sha256(raw_f8.tobytes(order="C")).hexdigest()


@dataclass(frozen=True, slots=True)
class AnchorIntegrityReceipt:
    bundle_path: str
    bundle_sha256: str
    spec_sha256: str
    reference_q_sha256: str
    reference_v_sha256: str
    efforts_sha256: str
    reference_engine: str
    steps: int
    dt_s: float
    nv: int
    substeps: int


@dataclass(frozen=True, slots=True)
class AnchorReplayReceipt:
    bundle_sha256: str
    checkpoints: tuple[int, ...]
    steps_per_checkpoint: int
    limits_off_verified: bool
    bit_exact: bool
    max_abs_dq: float
    max_abs_dv: float
    checkpoint_q_sha256: Mapping[int, str]
    checkpoint_v_sha256: Mapping[int, str]
    max_rel_dq: float = 0.0
    max_rel_dv: float = 0.0
    repeat_bit_exact: bool = True
    reference_bit_exact: bool = False

    def __post_init__(self) -> None:
        _pre(
            isinstance(self.repeat_bit_exact, bool)
            and isinstance(self.reference_bit_exact, bool)
            and isinstance(self.bit_exact, bool),
            "bit_exact fields: bool required",
        )
        _pre(
            self.bit_exact == (self.repeat_bit_exact and self.reference_bit_exact),
            "bit_exact must equal repeat_bit_exact and reference_bit_exact",
        )
        object.__setattr__(
            self,
            "checkpoint_q_sha256",
            MappingProxyType(dict(self.checkpoint_q_sha256)),
        )
        object.__setattr__(
            self,
            "checkpoint_v_sha256",
            MappingProxyType(dict(self.checkpoint_v_sha256)),
        )


def verify_canonical_anchor_integrity(
    bundle_path: Path | str | None = None,
) -> AnchorIntegrityReceipt:
    """Verify the frozen canonical MuJoCo bundle bytes, spec, and state digests."""
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    path = _anchor_path(bundle_path)
    _pre(path.is_file(), f"canonical anchor missing: {path}")
    b_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    _pre(
        hmac.compare_digest(b_sha, CANONICAL_ANCHOR_SHA256),
        f"bundle sha256 mismatch: {b_sha}",
    )
    bundle = InputBundle.load(path)
    s_sha = hashlib.sha256(bundle.spec_bytes).hexdigest()
    q_sha, v_sha, e_sha = (
        array_sha256(bundle.reference_q),
        array_sha256(bundle.reference_v),
        array_sha256(bundle.efforts),
    )
    checks = (
        (hmac.compare_digest(s_sha, CANONICAL_SPEC_SHA256), "spec sha256 mismatch"),
        (
            hmac.compare_digest(q_sha, CANONICAL_REF_Q_SHA256),
            "reference_q sha256 mismatch",
        ),
        (
            hmac.compare_digest(v_sha, CANONICAL_REF_V_SHA256),
            "reference_v sha256 mismatch",
        ),
        (
            hmac.compare_digest(e_sha, CANONICAL_EFFORTS_SHA256),
            "efforts sha256 mismatch",
        ),
        (bundle.reference_engine == CANONICAL_ANCHOR_ENGINE, "reference_engine drift"),
        (bundle.steps == CANONICAL_ANCHOR_STEPS, "anchor steps drift"),
        (math.isclose(bundle.dt_s, CANONICAL_ANCHOR_DT_S, abs_tol=1e-15), "dt_s drift"),
        (len(bundle.coordinate_order) == CANONICAL_ANCHOR_NV, "coordinate count drift"),
        (bundle.substeps == CANONICAL_ANCHOR_SUBSTEPS, "substeps drift"),
    )
    for ok, msg in checks:
        _pre(ok, msg)
    return AnchorIntegrityReceipt(
        str(path),
        b_sha,
        s_sha,
        q_sha,
        v_sha,
        e_sha,
        bundle.reference_engine,
        bundle.steps,
        bundle.dt_s,
        len(bundle.coordinate_order),
        bundle.substeps,
    )


def verify_mujoco_limits_off(plant: Any) -> None:
    """Audit every joint, tendon, and actuator limit flag across the full MuJoCo model."""
    model = getattr(plant, "model", None) or getattr(
        getattr(plant, "_adapter", None), "model", None
    )
    order = getattr(plant, "coordinate_order", None)
    if model is None or order is None:
        raise CanonicalAnchorError("MuJoCo plant required")
    _pre(
        isinstance(order, Sequence)
        and not isinstance(order, (str, bytes, bytearray))
        and len(order) > 0,
        "coordinate_order must be a non-empty sequence",
    )
    names = [_req_str("coordinate_order", n) for n in order]
    _pre(len(set(names)) == len(names), "duplicate joints in coordinate_order")

    njnt = _req_int("model.njnt", getattr(model, "njnt", None), 1)
    jnt_limited = getattr(model, "jnt_limited", None)
    if jnt_limited is None or len(jnt_limited) != njnt:
        raise CanonicalAnchorError("model.jnt_limited missing or length mismatch")
    limited_jnt_ids = [i for i in range(njnt) if bool(jnt_limited[i])]
    _pre(
        not limited_jnt_ids,
        f"canonical anchor requires anatomical limits OFF (joint ids: {limited_jnt_ids})",
    )
    _pre(
        len(names) == njnt,
        f"coordinate_order count ({len(names)}) != model.njnt ({njnt})",
    )
    seen_ids: set[int] = set()
    limited_named: list[str] = []
    for n in names:
        try:
            jnt = model.joint(n)
            jid = _req_int(f"joint({n!r}).id", jnt.id, 0, njnt - 1)
            if bool(jnt.limited[0]):
                limited_named.append(n)
        except CanonicalAnchorError:
            raise
        except Exception as exc:
            raise CanonicalAnchorError(f"missing/invalid joint {n!r}: {exc}") from exc
        _pre(jid not in seen_ids, f"duplicate joint id {jid} for {n!r}")
        seen_ids.add(jid)
    _pre(seen_ids == set(range(njnt)), "coordinate_order does not cover 0..njnt-1")
    _pre(
        not limited_named,
        f"canonical anchor requires anatomical limits OFF: {limited_named}",
    )

    ntendon = _req_int("model.ntendon", getattr(model, "ntendon", None), 0)
    tendon_limited = getattr(model, "tendon_limited", None)
    if tendon_limited is None or len(tendon_limited) != ntendon:
        raise CanonicalAnchorError("model.tendon_limited missing or length mismatch")
    limited_tendons = [i for i in range(ntendon) if bool(tendon_limited[i])]
    _pre(
        not limited_tendons,
        f"canonical anchor requires tendon limits OFF: {limited_tendons}",
    )

    nu = _req_int("model.nu", getattr(model, "nu", None), 0)
    for attr in ("actuator_forcelimited", "actuator_ctrllimited"):
        flags = getattr(model, attr, None)
        if flags is None or len(flags) != nu:
            raise CanonicalAnchorError(f"model.{attr} missing or length mismatch")
        active = [i for i in range(nu) if bool(flags[i])]
        _pre(
            not active,
            f"canonical anchor requires actuator limits OFF ({attr}: {active})",
        )
    act_flags = getattr(model, "actuator_actlimited", None)
    if act_flags is not None:
        _pre(len(act_flags) == nu, "model.actuator_actlimited length mismatch")
        active_act = [i for i in range(nu) if bool(act_flags[i])]
        _pre(
            not active_act,
            f"canonical anchor requires actuator limits OFF (actuator_actlimited: {active_act})",
        )


@dataclass(frozen=True, slots=True)
class _ReplayContext:
    """Owned inputs for one canonical-anchor replay checkpoint."""

    bundle: Any
    plant_a: Any
    plant_b: Any
    steps: int
    rel_tol_q: float
    rel_tol_v: float
    require_reference_bit_exact: bool


def _validate_replay_inputs(
    checkpoints: Sequence[int],
    steps_per_checkpoint: int,
    rel_tol_q: float,
    rel_tol_v: float,
    require_reference_bit_exact: bool,
    max_steps: int,
) -> tuple[tuple[int, ...], int, float, float]:
    """Validate replay arguments fail-closed and return normalized values."""
    steps = _req_int("steps_per_checkpoint", steps_per_checkpoint, 1, max_steps)
    rq_tol = _req_float("rel_tol_q", rel_tol_q, min_val=0.0)
    rv_tol = _req_float("rel_tol_v", rel_tol_v, min_val=0.0)
    _pre(
        rq_tol <= CANONICAL_REPLAY_REL_TOL_Q,
        f"rel_tol_q={rq_tol:g} looser than frozen {CANONICAL_REPLAY_REL_TOL_Q:g}",
    )
    _pre(
        rv_tol <= CANONICAL_REPLAY_REL_TOL_V,
        f"rel_tol_v={rv_tol:g} looser than frozen {CANONICAL_REPLAY_REL_TOL_V:g}",
    )
    _pre(
        isinstance(require_reference_bit_exact, bool),
        "require_reference_bit_exact: bool required",
    )
    _pre(
        isinstance(checkpoints, Sequence)
        and not isinstance(checkpoints, (str, bytes))
        and len(checkpoints) > 0,
        "checkpoints required",
    )
    ckpts = tuple(_req_int("checkpoint", c, 0, max_steps - steps) for c in checkpoints)
    _pre(len(set(ckpts)) == len(ckpts), "checkpoints must be unique")
    return ckpts, steps, rq_tol, rv_tol


def _replay_checkpoint(
    ctx: _ReplayContext, start: int
) -> tuple[float, float, float, float, str, str, bool]:
    """Replay both plants at one checkpoint and verify repeat/reference parity."""
    from src.shared.python.motion_matching.same_input.integrator import open_loop

    bundle, steps = ctx.bundle, ctx.steps
    roll_a = open_loop(
        ctx.plant_a,
        bundle.reference_q[start],
        bundle.reference_v[start],
        bundle.efforts[start : start + steps],
        dt_s=bundle.dt_s,
        policy=bundle.step_policy(),
    )
    roll_b = open_loop(
        ctx.plant_b,
        bundle.reference_q[start],
        bundle.reference_v[start],
        bundle.efforts[start : start + steps],
        dt_s=bundle.dt_s,
        policy=bundle.step_policy(),
    )
    _pre(
        roll_a.failure is None, f"canonical replay failed at {start}: {roll_a.failure}"
    )
    _pre(
        roll_b.failure is None,
        f"canonical repeat replay failed at {start}: {roll_b.failure}",
    )
    _pre(
        _arrays_bit_identical(roll_a.q, roll_b.q), f"non-bit-exact repeat q at {start}"
    )
    _pre(
        _arrays_bit_identical(roll_a.v, roll_b.v), f"non-bit-exact repeat v at {start}"
    )
    exp_q = bundle.reference_q[start : start + steps + 1]
    exp_v = bundle.reference_v[start : start + steps + 1]
    dq = float(np.abs(roll_a.q - exp_q).max())
    dv = float(np.abs(roll_a.v - exp_v).max())
    rel_dq = dq / max(float(np.linalg.norm(exp_q, ord=np.inf)), 1.0)
    rel_dv = dv / max(float(np.linalg.norm(exp_v, ord=np.inf)), 1.0)
    if ctx.require_reference_bit_exact:
        _pre(
            _arrays_bit_identical(roll_a.q, exp_q),
            f"non-bit-exact q at {start} (max_dq={dq:.3e})",
        )
        _pre(
            _arrays_bit_identical(roll_a.v, exp_v),
            f"non-bit-exact v at {start} (max_dv={dv:.3e})",
        )
    else:
        _pre(
            rel_dq <= ctx.rel_tol_q,
            f"canonical replay q drift at {start}: rel={rel_dq:.3e} > {ctx.rel_tol_q:.3e}",
        )
        _pre(
            rel_dv <= ctx.rel_tol_v,
            f"canonical replay v drift at {start}: rel={rel_dv:.3e} > {ctx.rel_tol_v:.3e}",
        )
    ref_exact = _arrays_bit_identical(roll_a.q, exp_q) and _arrays_bit_identical(
        roll_a.v, exp_v
    )
    return (
        dq,
        dv,
        rel_dq,
        rel_dv,
        array_sha256(roll_a.q),
        array_sha256(roll_a.v),
        ref_exact,
    )


def verify_canonical_anchor_replay(
    bundle_path: Path | str | None = None,
    *,
    checkpoints: Sequence[int] = DEFAULT_REPLAY_CHECKPOINTS,
    steps_per_checkpoint: int = 3,
    rel_tol_q: float = CANONICAL_REPLAY_REL_TOL_Q,
    rel_tol_v: float = CANONICAL_REPLAY_REL_TOL_V,
    require_reference_bit_exact: bool = False,
) -> AnchorReplayReceipt:
    """Replay the canonical anchor in MuJoCo (limits OFF); repeatability is bit-exact, reference fidelity is reported separately."""
    from src.shared.python.motion_matching.same_input.bundle import InputBundle
    from src.shared.python.motion_matching.same_input.plant import VectorPlant

    path = _anchor_path(bundle_path)
    integrity = verify_canonical_anchor_integrity(path)
    ckpts, steps, rq_tol, rv_tol = _validate_replay_inputs(
        checkpoints,
        steps_per_checkpoint,
        rel_tol_q,
        rel_tol_v,
        require_reference_bit_exact,
        integrity.steps,
    )
    bundle = InputBundle.load(path)
    plant_a = VectorPlant(CANONICAL_ANCHOR_ENGINE, bundle.spec_bytes)
    plant_b = VectorPlant(CANONICAL_ANCHOR_ENGINE, bundle.spec_bytes)
    verify_mujoco_limits_off(plant_a)
    verify_mujoco_limits_off(plant_b)
    ctx = _ReplayContext(
        bundle, plant_a, plant_b, steps, rq_tol, rv_tol, require_reference_bit_exact
    )
    max_dq, max_dv, max_rel_dq, max_rel_dv = 0.0, 0.0, 0.0, 0.0
    reference_bit_exact = True
    q_dig: dict[int, str] = {}
    v_dig: dict[int, str] = {}
    for start in ckpts:
        (
            dq,
            dv,
            rel_dq,
            rel_dv,
            q_dig[start],
            v_dig[start],
            ref_exact,
        ) = _replay_checkpoint(ctx, start)
        reference_bit_exact = reference_bit_exact and ref_exact
        max_dq, max_dv = max(max_dq, dq), max(max_dv, dv)
        max_rel_dq, max_rel_dv = max(max_rel_dq, rel_dq), max(max_rel_dv, rel_dv)
    post_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    _pre(
        hmac.compare_digest(post_sha, CANONICAL_ANCHOR_SHA256),
        "canonical anchor mutated during replay",
    )
    rec = AnchorReplayReceipt(
        post_sha,
        ckpts,
        steps,
        True,
        reference_bit_exact,
        max_dq,
        max_dv,
        q_dig,
        v_dig,
        max_rel_dq=max_rel_dq,
        max_rel_dv=max_rel_dv,
        repeat_bit_exact=True,
        reference_bit_exact=reference_bit_exact,
    )
    ensure(
        rec.repeat_bit_exact and rec.limits_off_verified, "replay gate postcondition"
    )
    return rec


@dataclass(frozen=True, slots=True)
class SwingEvent:
    name: str
    index: int
    time_s: float
    rule: str
    metric_value: float

    def __post_init__(self) -> None:
        _pre(self.name in SWING_EVENT_NAMES, f"unknown swing event: {self.name!r}")
        _req_int("index", self.index, 0)
        _req_float("time_s", self.time_s)
        _req_str("rule", self.rule)
        _req_float("metric_value", self.metric_value)


@dataclass(frozen=True, slots=True)
class CanonicalSwingEvents:
    """Ordered 5-event swing timeline: address < takeaway < lead_arm_parallel < top < impact."""

    address: SwingEvent
    takeaway: SwingEvent
    lead_arm_parallel: SwingEvent
    top: SwingEvent
    impact: SwingEvent

    def __post_init__(self) -> None:
        ordered = (
            self.address,
            self.takeaway,
            self.lead_arm_parallel,
            self.top,
            self.impact,
        )
        _pre(
            tuple(e.name for e in ordered) == SWING_EVENT_NAMES, "event names mismatch"
        )
        idxs, ts = [e.index for e in ordered], [e.time_s for e in ordered]
        _pre(all(a < b for a, b in pairwise(idxs)), f"non-increasing indices: {idxs}")
        _pre(all(a < b for a, b in pairwise(ts)), f"non-increasing times: {ts}")

    def by_name(self) -> dict[str, SwingEvent]:
        """Map each event name to its event, in swing order."""
        return {
            e.name: e
            for e in (
                self.address,
                self.takeaway,
                self.lead_arm_parallel,
                self.top,
                self.impact,
            )
        }

    def indices(self) -> dict[str, int]:
        """Map each event name to its frame index, in swing order."""
        return {name: ev.index for name, ev in self.by_name().items()}


def detect_canonical_swing_events(
    time_s: Any,
    *,
    clubhead: Any,
    lead_shoulder: Any,
    lead_wrist: Any,
    takeaway_displacement_m: float = TAKEAWAY_DISPLACEMENT_M,
    height_tol_m: float = IMPACT_HEIGHT_TOL_M,
    ball_radius_m: float = IMPACT_BALL_RADIUS_M,
) -> CanonicalSwingEvents:
    """Detect address, takeaway, lead_arm_parallel, top, and impact deterministically."""
    t = _req_array("time_s", time_s, ndim=1)
    n = t.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        dt = np.diff(t)
    _pre(
        n >= 5 and bool(np.all(np.isfinite(dt))) and bool(np.all(dt > 0.0)),
        "time_s must strictly increase with finite intervals",
    )
    ch = _req_array("clubhead", clubhead, ndim=2, cols=3)
    sh = _req_array("lead_shoulder", lead_shoulder, ndim=2, cols=3)
    wr = _req_array("lead_wrist", lead_wrist, ndim=2, cols=3)
    _pre(ch.shape[0] == n and sh.shape[0] == n and wr.shape[0] == n, "length mismatch")
    disp_t = _req_float("takeaway_displacement_m", takeaway_displacement_m, pos=True)
    h_tol = _req_float("height_tol_m", height_tol_m, pos=True)
    r_ball = _req_float("ball_radius_m", ball_radius_m, pos=True)
    try:
        top_i = top_of_backswing_index(t, ch)
        imp_i = impact_frame(t, ch, height_tol_m=h_tol, ball_radius_m=r_ball)
    except ValueError as exc:
        raise CanonicalAnchorError(str(exc)) from exc
    with np.errstate(over="ignore", invalid="ignore"):
        disp = np.linalg.norm(ch - ch[0], axis=1)
        arm = wr - sh
        arm_n = np.linalg.norm(arm, axis=1)
    _pre(bool(np.all(np.isfinite(disp))), "clubhead displacement overflow")
    _pre(
        bool(np.all(np.isfinite(arm_n))) and bool(np.all(arm_n > 1e-6)),
        "lead arm segment has degenerate or non-finite length",
    )
    hits = np.flatnonzero(disp[1:top_i] > disp_t)
    _pre(hits.size > 0, "takeaway: clubhead never exceeds displacement threshold")
    tk_i = int(hits[0]) + 1
    arm_z = arm[:, 2] / arm_n
    lap_i: int | None = None
    for k in range(tk_i, top_i):
        if arm_z[k] < 0.0 < arm_z[k + 1]:
            cand = k if abs(arm_z[k]) <= abs(arm_z[k + 1]) else k + 1
            if cand == tk_i and k + 1 < top_i:
                cand = k + 1
            if tk_i < cand < top_i:
                lap_i = cand
                break
        elif k > tk_i and arm_z[k] == 0.0 and arm_z[k + 1] > 0.0:
            lap_i = k
            break
    if lap_i is None or not (tk_i < lap_i < top_i):
        raise CanonicalAnchorError("lead_arm_parallel: no upward crossing")
    return CanonicalSwingEvents(
        SwingEvent("address", 0, float(t[0]), "start", 0.0),
        SwingEvent(
            "takeaway",
            tk_i,
            float(t[tk_i]),
            "clubhead_displacement_gt_threshold",
            float(disp[tk_i]),
        ),
        SwingEvent(
            "lead_arm_parallel",
            lap_i,
            float(t[lap_i]),
            "lead_arm_upward_level_crossing",
            float(arm_z[lap_i]),
        ),
        SwingEvent(
            "top",
            top_i,
            float(t[top_i]),
            "clubhead_min_speed_before_peak",
            float(disp[top_i]),
        ),
        SwingEvent(
            "impact",
            imp_i,
            float(t[imp_i]),
            "clubhead_peak_speed_at_ball",
            float(disp[imp_i]),
        ),
    )


@dataclass(frozen=True, slots=True)
class BandTolerance:
    metric: str
    unit: str
    max_abs_delta: float
    is_hard_zero_gate: bool = False

    def __post_init__(self) -> None:
        _req_str("metric", self.metric)
        _req_str("unit", self.unit)
        val = _req_float("max_abs_delta", self.max_abs_delta, min_val=0.0)
        _pre(
            isinstance(self.is_hard_zero_gate, bool), "is_hard_zero_gate: bool required"
        )
        _pre(not self.is_hard_zero_gate or val == 0.0, "hard zero gate needs 0.0 band")


@dataclass(frozen=True, slots=True)
class BandedToleranceProfile:
    bands: tuple[BandTolerance, ...]
    schema_version: str = VARIANT_SCHEMA_VERSION
    profile_id: str = "ep17904-default-v1"

    def __post_init__(self) -> None:
        _pre(self.schema_version == VARIANT_SCHEMA_VERSION, "schema_version mismatch")
        _req_str("profile_id", self.profile_id)
        _pre(isinstance(self.bands, tuple) and len(self.bands) > 0, "bands non-empty")
        _pre(
            all(isinstance(b, BandTolerance) for b in self.bands),
            "BandTolerance required",
        )
        names = [b.metric for b in self.bands]
        _pre(len(set(names)) == len(names), "duplicate metric in profile")

    def to_dict(self) -> dict[str, Any]:
        """Return the profile and its bands as a plain dictionary."""
        return asdict(self)


DEFAULT_BANDED_TOLERANCES = BandedToleranceProfile(
    bands=(
        BandTolerance("event_time_delta_s", "s", 0.025),
        BandTolerance("clubhead_speed_delta_ms", "m/s", 1.5),
        BandTolerance("face_angle_delta_deg", "deg", 2.0),
        BandTolerance("club_path_delta_deg", "deg", 2.0),
        BandTolerance("joint_angle_rmse_rad", "rad", 0.08),
        BandTolerance("pelvis_position_delta_m", "m", 0.03),
        BandTolerance("closure_residual_m", "m", 0.005),
        BandTolerance("max_rom_violation_rad", "rad", 0.0, is_hard_zero_gate=True),
        BandTolerance("max_torque_violation_nm", "N*m", 0.0, is_hard_zero_gate=True),
    )
)


def _check_raw_output_path_syntax(raw: str) -> None:
    """Reject NUL bytes, UNC/device prefixes, traversal, ADS, and reserved device names."""
    _pre(bool(raw.strip()), "output_path required")
    _pre("\x00" not in raw, "output_path must not contain NUL bytes")
    _pre(
        not raw.startswith(("\\\\", "//")),
        "output_path must not use UNC or Windows device prefixes",
    )
    if _DRIVE_PREFIX_RE.match(raw):
        _pre(
            os.name == "nt" and bool(_DRIVE_ABS_RE.match(raw)),
            "output_path drive prefix rejected",
        )
        rest = raw[2:]
    else:
        rest = raw
    _pre(":" not in rest, "output_path must not contain colons or NTFS ADS")
    posix_parts = PurePosixPath(rest.replace("\\", "/")).parts
    _pre(".." not in posix_parts, "output_path must not contain '..' traversal")
    for part in posix_parts:
        if part in ("", "/"):
            continue
        stem = part.rstrip(" .").split(".", 1)[0]
        _pre(
            not _WINDOWS_RESERVED_RE.match(stem),
            f"output_path contains reserved Windows device name: {part!r}",
        )


def _check_no_symlink_escape(candidate: Path, boundary: Path | None) -> None:
    """Reject symlinks that escape the boundary or their containing parent."""
    try:
        resolved_candidate = candidate.resolve()
        if boundary is not None:
            resolved_boundary = boundary.resolve()
            _pre(
                resolved_candidate.is_relative_to(resolved_boundary)
                and resolved_candidate != resolved_boundary,
                f"output_path escapes allowed root: {resolved_boundary}",
            )
            return
        probe = candidate
        while True:
            if probe.is_symlink():
                target = probe.resolve()
                parent_resolved = probe.parent.resolve()
                _pre(
                    target.is_relative_to(parent_resolved),
                    f"output_path symlink escapes directory: {probe}",
                )
            if probe.parent == probe:
                break
            probe = probe.parent
    except CanonicalAnchorError:
        raise
    except (OSError, ValueError) as exc:
        raise CanonicalAnchorError(f"invalid output_path: {exc}") from exc


def validate_variant_output_path(
    output_path: Path | str,
    anchor_path: Path | str | None = None,
    *,
    allowed_root: Path | str | None = None,
) -> Path:
    """Resolve and confine a variant output path, refusing anchor overlap or escapes."""
    _pre(isinstance(output_path, (Path, str)), "output_path must be Path or str")
    raw = str(output_path)
    _check_raw_output_path_syntax(raw)
    try:
        raw_path = Path(raw)
        anchor = _anchor_path(anchor_path).resolve()
        boundary: Path | None = None
        if allowed_root is not None:
            _pre(
                isinstance(allowed_root, (Path, str))
                and "\x00" not in str(allowed_root),
                "allowed_root invalid",
            )
            boundary = Path(allowed_root).resolve()
            candidate = raw_path if raw_path.is_absolute() else boundary / raw_path
        elif not raw_path.is_absolute():
            boundary = _REPO_ROOT.resolve()
            candidate = boundary / raw_path
        else:
            candidate = raw_path
            repo_root = _REPO_ROOT.resolve()
            if raw_path.is_relative_to(repo_root):
                boundary = repo_root
        out = candidate.resolve()
    except CanonicalAnchorError:
        raise
    except (OSError, ValueError) as exc:
        raise CanonicalAnchorError(f"invalid output_path: {exc}") from exc

    if out == anchor or out.is_relative_to(anchor) or anchor.is_relative_to(out):
        raise AnchorOverwriteError(
            f"variant output path overlaps or aliases canonical anchor: {anchor}"
        )
    _check_no_symlink_escape(candidate, boundary)
    return out


def _artifact_digest(payload: Mapping[str, Any]) -> str:
    _pre(isinstance(payload, Mapping), "payload must be a mapping")
    body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
    _validate_json_value(body)
    try:
        encoded = json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise CanonicalAnchorError(f"non-canonical JSON payload: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class VariantArtifact:
    schema_version: str
    variant_id: str
    controller_mode: str
    limits_enabled: bool
    anchor_bundle_sha256: str
    anchor_spec_sha256: str
    output_path: str
    tolerance_profile_id: str
    event_indices: Mapping[str, int]
    measured_deltas: Mapping[str, float]
    passed: bool
    violations: tuple[str, ...]
    artifact_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "event_indices", MappingProxyType(dict(self.event_indices))
        )
        object.__setattr__(
            self, "measured_deltas", MappingProxyType(dict(self.measured_deltas))
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the sealed receipt as a JSON-serializable dictionary."""
        return {
            "schema_version": self.schema_version,
            "variant_id": self.variant_id,
            "controller_mode": self.controller_mode,
            "limits_enabled": self.limits_enabled,
            "anchor_bundle_sha256": self.anchor_bundle_sha256,
            "anchor_spec_sha256": self.anchor_spec_sha256,
            "output_path": self.output_path,
            "tolerance_profile_id": self.tolerance_profile_id,
            "event_indices": dict(self.event_indices),
            "measured_deltas": dict(self.measured_deltas),
            "passed": self.passed,
            "violations": list(self.violations),
            "artifact_sha256": self.artifact_sha256,
        }


@dataclass(frozen=True, slots=True)
class VariantEvaluationContext:
    """Owned evaluation context: tolerance profile plus anchor confinement roots."""

    tolerance_profile: BandedToleranceProfile = DEFAULT_BANDED_TOLERANCES
    anchor_path: Path | str | None = None
    allowed_root: Path | str | None = None


def _validate_and_score_variant_metrics(
    event_indices: Mapping[str, Any],
    measured_deltas: Mapping[str, Any],
    tolerance_profile: BandedToleranceProfile,
) -> tuple[dict[str, int], dict[str, float], list[str]]:
    _pre(
        isinstance(event_indices, Mapping)
        and set(event_indices) == set(SWING_EVENT_NAMES),
        f"event_indices must match {SWING_EVENT_NAMES}",
    )
    ev_clean = {
        n: _req_int(
            f"event_indices[{n!r}]", event_indices[n], 0, CANONICAL_ANCHOR_STEPS - 1
        )
        for n in SWING_EVENT_NAMES
    }
    expected_dt = (
        max(
            abs(ev_clean[n] - c)
            for n, c in zip(SWING_EVENT_NAMES, DEFAULT_REPLAY_CHECKPOINTS, strict=True)
        )
        * CANONICAL_ANCHOR_DT_S
    )
    vals = [ev_clean[n] for n in SWING_EVENT_NAMES]
    _pre(all(a < b for a, b in pairwise(vals)), f"event_indices out of order: {vals}")
    _pre(isinstance(measured_deltas, Mapping), "measured_deltas mapping required")
    expected = {b.metric for b in tolerance_profile.bands}
    unknown = sorted(str(k) for k in set(measured_deltas) - expected)
    _pre(not unknown, f"unknown metrics in measured_deltas: {unknown}")
    deltas_clean: dict[str, float] = {}
    viols: list[str] = []
    for b in tolerance_profile.bands:
        _pre(b.metric in measured_deltas, f"missing metric {b.metric!r}")
        v = _req_float(f"measured_deltas[{b.metric!r}]", measured_deltas[b.metric])
        if b.metric == "event_time_delta_s":
            _pre(
                math.isclose(v, expected_dt, rel_tol=0.0, abs_tol=1e-12),
                f"event_time_delta_s={v:g} contradicts event_indices "
                f"(derived {expected_dt:g} s vs canonical anchor)",
            )
        deltas_clean[b.metric] = v
        if abs(v) > b.max_abs_delta:
            viols.append(f"{b.metric}={v:g} {b.unit} > +/-{b.max_abs_delta:g} {b.unit}")
    return ev_clean, deltas_clean, viols


def evaluate_variant_against_anchor(
    *,
    variant_id: str,
    controller_mode: str,
    limits_enabled: bool,
    output_path: Path | str,
    event_indices: Mapping[str, Any],
    measured_deltas: Mapping[str, Any],
    context: VariantEvaluationContext = VariantEvaluationContext(),
) -> VariantArtifact:
    """Evaluate a capped variant against predeclared bands and seal a versioned receipt."""
    _pre(
        isinstance(variant_id, str) and bool(_SLUG_RE.match(variant_id)),
        "bad variant_id",
    )
    _pre(controller_mode in ALLOWED_CONTROLLER_MODES, f"bad mode: {controller_mode!r}")
    _pre(isinstance(limits_enabled, bool), "limits_enabled: bool required")
    _pre(
        limits_enabled is (controller_mode != "limits_off_anchor"),
        f"limits_enabled={limits_enabled} contradicts controller_mode={controller_mode!r}",
    )
    _pre(isinstance(context, VariantEvaluationContext), "context required")
    tolerance_profile = context.tolerance_profile
    _pre(isinstance(tolerance_profile, BandedToleranceProfile), "profile required")
    safe_out = validate_variant_output_path(
        output_path, context.anchor_path, allowed_root=context.allowed_root
    )
    ev_clean, deltas_clean, viols = _validate_and_score_variant_metrics(
        event_indices, measured_deltas, tolerance_profile
    )
    base = (
        _REPO_ROOT if context.allowed_root is None else Path(context.allowed_root)
    ).resolve()
    sealed_out = (
        safe_out.relative_to(base).as_posix()
        if safe_out.is_relative_to(base)
        else str(safe_out)
    )
    fields: dict[str, Any] = {
        "schema_version": VARIANT_SCHEMA_VERSION,
        "variant_id": variant_id,
        "controller_mode": controller_mode,
        "limits_enabled": limits_enabled,
        "anchor_bundle_sha256": CANONICAL_ANCHOR_SHA256,
        "anchor_spec_sha256": CANONICAL_SPEC_SHA256,
        "output_path": sealed_out,
        "tolerance_profile_id": tolerance_profile.profile_id,
        "event_indices": ev_clean,
        "measured_deltas": deltas_clean,
        "passed": not viols,
        "violations": viols,
    }
    return VariantArtifact(
        **{
            **fields,
            "violations": tuple(viols),
            "artifact_sha256": _artifact_digest(fields),
        }
    )


def verify_variant_artifact_dict(
    payload: Mapping[str, Any],
    *,
    tolerance_profile: BandedToleranceProfile = DEFAULT_BANDED_TOLERANCES,
    anchor_path: Path | str | None = None,
    allowed_root: Path | str | None = None,
) -> None:
    """Fail-closed verifier rejecting tampered verdicts, digests, or anchor overwrites."""
    _pre(isinstance(payload, Mapping), "payload must be a mapping")
    _validate_json_value(payload)
    provided_keys = set(payload.keys())
    missing = sorted(_EXPECTED_ARTIFACT_KEYS - provided_keys)
    extra = sorted(provided_keys - _EXPECTED_ARTIFACT_KEYS)
    _pre(not missing, f"missing required field(s): {missing}")
    _pre(not extra, f"unexpected smuggled field(s): {extra}")
    _pre(payload["schema_version"] == VARIANT_SCHEMA_VERSION, "schema mismatch")
    anchor_sha = payload["anchor_bundle_sha256"]
    spec_sha = payload["anchor_spec_sha256"]
    _pre(
        isinstance(anchor_sha, str)
        and hmac.compare_digest(anchor_sha, CANONICAL_ANCHOR_SHA256),
        "anchor sha mismatch",
    )
    _pre(
        isinstance(spec_sha, str)
        and hmac.compare_digest(spec_sha, CANONICAL_SPEC_SHA256),
        "spec sha mismatch",
    )
    _pre(
        payload["tolerance_profile_id"] == tolerance_profile.profile_id,
        "tolerance_profile_id mismatch",
    )
    _pre(isinstance(payload["passed"], bool), "passed: bool required")
    _pre(
        isinstance(payload["violations"], list)
        and all(isinstance(v, str) for v in payload["violations"]),
        "violations: list[str] required",
    )
    sig = payload["artifact_sha256"]
    _pre(isinstance(sig, str) and bool(_HEX64_RE.match(sig)), "artifact_sha256 64-hex")
    _pre(
        hmac.compare_digest(sig, _artifact_digest(payload)),
        "artifact_sha256 verification failed",
    )
    rebuilt = evaluate_variant_against_anchor(
        variant_id=payload["variant_id"],
        controller_mode=payload["controller_mode"],
        limits_enabled=payload["limits_enabled"],
        output_path=payload["output_path"],
        event_indices=payload["event_indices"],
        measured_deltas=payload["measured_deltas"],
        context=VariantEvaluationContext(
            tolerance_profile=tolerance_profile,
            anchor_path=anchor_path,
            allowed_root=allowed_root,
        ),
    )
    _pre(payload["output_path"] == rebuilt.output_path, "non-canonical output_path")
    _pre(payload["passed"] is rebuilt.passed, "forged passed verdict rejected")
    _pre(list(rebuilt.violations) == payload["violations"], "forged violations")
    _pre(
        hmac.compare_digest(sig, rebuilt.artifact_sha256),
        "recomputed artifact_sha256 mismatch",
    )
