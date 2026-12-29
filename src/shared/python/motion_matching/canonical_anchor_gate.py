"""E1 Frozen Canonical Anchor & Tolerance Contract (Gate 0, #17921 / Epic #17904).

Locks the canonical best-fit MuJoCo swing replay with anatomical limits OFF so
it remains bit-exact across E2-E4, defines deterministic 5-event swing markers
(address, takeaway, lead_arm_parallel, top, impact), and declares the versioned
banded tolerance schema for ROM- and torque-capped variant artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ContractViolationError, ensure, require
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
SWING_EVENT_NAMES = ("address", "takeaway", "lead_arm_parallel", "top", "impact")
DEFAULT_REPLAY_CHECKPOINTS = (0, 148, 860, 1103, 1326)
VARIANT_SCHEMA_VERSION = "canonical-anchor-variant/v1"
ALLOWED_CONTROLLER_MODES = (
    "limits_off_anchor",
    "rom_capped",
    "torque_capped",
    "constrained_qp_retuned",
)
_SLUG_RE = re.compile(r"^[a-zA-Z0-9._-]{3,64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_ROOT = Path(__file__).resolve().parents[4]


class CanonicalAnchorError(ValueError):
    """Fail-closed error for anchor, swing-event, or tolerance violations."""


class AnchorOverwriteError(CanonicalAnchorError):
    """Raised when a variant path targets or aliases the canonical anchor."""


def _pre(
    cond: bool, msg: str, err: type[CanonicalAnchorError] = CanonicalAnchorError
) -> None:
    try:
        require(bool(cond), msg)
    except ContractViolationError as exc:
        raise err(str(exc)) from exc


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
    out = float(val)
    _pre(math.isfinite(out), f"{name}: NaN/Inf rejected")
    _pre(not pos or out > 0.0, f"{name}: must be > 0")
    _pre(min_val is None or out >= min_val, f"{name}: must be >= {min_val}")
    return out


def _req_str(name: str, val: Any) -> str:
    _pre(isinstance(val, str) and bool(val.strip()), f"{name}: non-empty str required")
    return str(val)


def _req_array(
    name: str, raw: Any, ndim: int | None = None, cols: int | None = None
) -> Array:
    _pre(not isinstance(raw, (bool, np.bool_, str, bytes)), f"{name}: array required")
    arr = np.asarray(raw)
    _pre(arr.dtype.kind in "fiu", f"{name}: numeric array required")
    _pre(arr.size > 0 and bool(np.all(np.isfinite(arr))), f"{name}: finite non-empty")
    _pre(ndim is None or arr.ndim == ndim, f"{name}: ndim must be {ndim}")
    _pre(cols is None or arr.shape[-1] == cols, f"{name}: last dim must be {cols}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _anchor_path(path: Path | str | None = None) -> Path:
    if path is None:
        return _REPO_ROOT / CANONICAL_ANCHOR_RELPATH
    _pre(isinstance(path, (Path, str)) and bool(str(path).strip()), "anchor_path empty")
    return Path(path)


def array_sha256(raw: Any) -> str:
    """Canonical little-endian float64 SHA-256 hex digest (normalizing -0.0)."""
    norm = np.ascontiguousarray(_req_array("array", raw) + 0.0, dtype="<f8")
    return hashlib.sha256(norm.tobytes(order="C")).hexdigest()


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
    checkpoint_q_sha256: dict[int, str]
    checkpoint_v_sha256: dict[int, str]


def verify_canonical_anchor_integrity(
    bundle_path: Path | str | None = None,
) -> AnchorIntegrityReceipt:
    """Verify the frozen canonical MuJoCo bundle bytes, spec, and state digests."""
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    path = _anchor_path(bundle_path)
    _pre(path.is_file(), f"canonical anchor missing: {path}")
    b_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    _pre(b_sha == CANONICAL_ANCHOR_SHA256, f"bundle sha256 mismatch: {b_sha}")
    bundle = InputBundle.load(path)
    s_sha = hashlib.sha256(bundle.spec_bytes).hexdigest()
    q_sha, v_sha, e_sha = (
        array_sha256(bundle.reference_q),
        array_sha256(bundle.reference_v),
        array_sha256(bundle.efforts),
    )
    checks = (
        (s_sha == CANONICAL_SPEC_SHA256, "spec sha256 mismatch"),
        (q_sha == CANONICAL_REF_Q_SHA256, "reference_q sha256 mismatch"),
        (v_sha == CANONICAL_REF_V_SHA256, "reference_v sha256 mismatch"),
        (e_sha == CANONICAL_EFFORTS_SHA256, "efforts sha256 mismatch"),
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
    """Assert every coordinate joint in the MuJoCo anchor has anatomical limits OFF."""
    model = getattr(plant, "model", None) or getattr(
        getattr(plant, "_adapter", None), "model", None
    )
    order = getattr(plant, "coordinate_order", None)
    if model is None or order is None:
        raise CanonicalAnchorError("MuJoCo plant required")
    limited = [n for n in order if bool(model.joint(n).limited[0])]
    _pre(not limited, f"canonical anchor requires anatomical limits OFF: {limited}")


def verify_canonical_anchor_replay(
    bundle_path: Path | str | None = None,
    *,
    checkpoints: Sequence[int] = DEFAULT_REPLAY_CHECKPOINTS,
    steps_per_checkpoint: int = 3,
) -> AnchorReplayReceipt:
    """Replay the canonical anchor in MuJoCo (limits OFF) and assert bit-exactness."""
    from src.shared.python.motion_matching.same_input.bundle import InputBundle
    from src.shared.python.motion_matching.same_input.integrator import open_loop
    from src.shared.python.motion_matching.same_input.plant import VectorPlant

    path = _anchor_path(bundle_path)
    integrity = verify_canonical_anchor_integrity(path)
    steps = _req_int("steps_per_checkpoint", steps_per_checkpoint, 1, integrity.steps)
    _pre(
        isinstance(checkpoints, Sequence)
        and not isinstance(checkpoints, (str, bytes))
        and len(checkpoints) > 0,
        "checkpoints required",
    )
    ckpts = tuple(
        _req_int("checkpoint", c, 0, integrity.steps - steps) for c in checkpoints
    )
    bundle = InputBundle.load(path)
    plant = VectorPlant(CANONICAL_ANCHOR_ENGINE, bundle.spec_bytes)
    verify_mujoco_limits_off(plant)
    max_dq, max_dv, q_dig, v_dig = 0.0, 0.0, {}, {}
    for start in ckpts:
        roll = open_loop(
            plant,
            bundle.reference_q[start],
            bundle.reference_v[start],
            bundle.efforts[start : start + steps],
            dt_s=bundle.dt_s,
            policy=bundle.step_policy(),
        )
        _pre(
            roll.failure is None, f"canonical replay failed at {start}: {roll.failure}"
        )
        exp_q = bundle.reference_q[start : start + steps + 1]
        exp_v = bundle.reference_v[start : start + steps + 1]
        max_dq = max(max_dq, float(np.abs(roll.q - exp_q).max()))
        max_dv = max(max_dv, float(np.abs(roll.v - exp_v).max()))
        _pre(bool(np.array_equal(roll.q, exp_q)), f"non-bit-exact q at {start}")
        _pre(bool(np.array_equal(roll.v, exp_v)), f"non-bit-exact v at {start}")
        q_dig[start], v_dig[start] = array_sha256(roll.q), array_sha256(roll.v)
    post_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    _pre(post_sha == CANONICAL_ANCHOR_SHA256, "canonical anchor mutated during replay")
    rec = AnchorReplayReceipt(
        post_sha,
        ckpts,
        steps,
        True,
        max_dq == 0.0 and max_dv == 0.0,
        max_dq,
        max_dv,
        q_dig,
        v_dig,
    )
    ensure(rec.bit_exact and rec.limits_off_verified, "replay gate postcondition")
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
    _pre(n >= 5 and bool(np.all(np.diff(t) > 0.0)), "time_s must strictly increase")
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
    disp = np.linalg.norm(ch - ch[0], axis=1)
    hits = np.flatnonzero(disp[1:top_i] > disp_t)
    _pre(hits.size > 0, "takeaway: clubhead never exceeds displacement threshold")
    tk_i = int(hits[0]) + 1
    arm = wr - sh
    arm_n = np.linalg.norm(arm, axis=1)
    _pre(bool(np.all(arm_n > 1e-6)), "lead arm segment has degenerate zero length")
    arm_z = arm[:, 2] / arm_n
    lap_i = next(
        (
            k if abs(arm_z[k]) <= abs(arm_z[k + 1]) else k + 1
            for k in range(tk_i, top_i)
            if (arm_z[k] <= 0.0 < arm_z[k + 1]) or arm_z[k] == 0.0
        ),
        None,
    )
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


def validate_variant_output_path(
    output_path: Path | str, anchor_path: Path | str | None = None
) -> Path:
    """Resolve a variant artifact path and refuse overwriting the canonical anchor."""
    _pre(
        isinstance(output_path, (Path, str)) and bool(str(output_path).strip()),
        "output_path required",
    )
    out = Path(output_path).resolve()
    anchor = _anchor_path(anchor_path).resolve()
    _pre(
        out != anchor,
        f"variant must never overwrite anchor: {anchor}",
        AnchorOverwriteError,
    )
    return out


def _artifact_digest(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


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
    event_indices: dict[str, int]
    measured_deltas: dict[str, float]
    passed: bool
    violations: tuple[str, ...]
    artifact_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Return the sealed receipt as a JSON-serializable dictionary."""
        out = asdict(self)
        out["violations"] = list(self.violations)
        return out


def evaluate_variant_against_anchor(
    *,
    variant_id: str,
    controller_mode: str,
    limits_enabled: bool,
    output_path: Path | str,
    event_indices: Mapping[str, Any],
    measured_deltas: Mapping[str, Any],
    tolerance_profile: BandedToleranceProfile = DEFAULT_BANDED_TOLERANCES,
    anchor_path: Path | str | None = None,
) -> VariantArtifact:
    """Evaluate a capped variant against predeclared bands and seal a versioned receipt."""
    _pre(
        isinstance(variant_id, str) and bool(_SLUG_RE.match(variant_id)),
        "bad variant_id",
    )
    _pre(controller_mode in ALLOWED_CONTROLLER_MODES, f"bad mode: {controller_mode!r}")
    _pre(isinstance(limits_enabled, bool), "limits_enabled: bool required")
    _pre(
        controller_mode == "limits_off_anchor" or limits_enabled,
        "capped mode requires limits_enabled=True",
    )
    _pre(isinstance(tolerance_profile, BandedToleranceProfile), "profile required")
    safe_out = validate_variant_output_path(output_path, anchor_path)
    _pre(
        isinstance(event_indices, Mapping)
        and set(event_indices) == set(SWING_EVENT_NAMES),
        f"event_indices must match {SWING_EVENT_NAMES}",
    )
    ev_clean = {
        n: _req_int(f"event_indices[{n!r}]", event_indices[n], 0)
        for n in SWING_EVENT_NAMES
    }
    vals = [ev_clean[n] for n in SWING_EVENT_NAMES]
    _pre(all(a < b for a, b in pairwise(vals)), f"event_indices out of order: {vals}")
    _pre(isinstance(measured_deltas, Mapping), "measured_deltas mapping required")
    deltas_clean: dict[str, float] = {}
    viols: list[str] = []
    for b in tolerance_profile.bands:
        _pre(b.metric in measured_deltas, f"missing metric {b.metric!r}")
        v = _req_float(f"measured_deltas[{b.metric!r}]", measured_deltas[b.metric])
        deltas_clean[b.metric] = v
        if abs(v) > b.max_abs_delta:
            viols.append(f"{b.metric}={v:g} {b.unit} > +/-{b.max_abs_delta:g} {b.unit}")
    fields: dict[str, Any] = {
        "schema_version": VARIANT_SCHEMA_VERSION,
        "variant_id": variant_id,
        "controller_mode": controller_mode,
        "limits_enabled": limits_enabled,
        "anchor_bundle_sha256": CANONICAL_ANCHOR_SHA256,
        "anchor_spec_sha256": CANONICAL_SPEC_SHA256,
        "output_path": str(safe_out),
        "tolerance_profile_id": tolerance_profile.profile_id,
        "event_indices": ev_clean,
        "measured_deltas": deltas_clean,
        "passed": len(viols) == 0,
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
) -> None:
    """Fail-closed verifier rejecting tampered verdicts, digests, or anchor overwrites."""
    _pre(isinstance(payload, Mapping), "payload must be a mapping")
    _pre(payload.get("schema_version") == VARIANT_SCHEMA_VERSION, "schema mismatch")
    _pre(
        payload.get("anchor_bundle_sha256") == CANONICAL_ANCHOR_SHA256,
        "anchor sha mismatch",
    )
    _pre(
        payload.get("anchor_spec_sha256") == CANONICAL_SPEC_SHA256, "spec sha mismatch"
    )
    _pre(
        payload.get("tolerance_profile_id") == tolerance_profile.profile_id,
        "tolerance_profile_id mismatch",
    )
    for key in (
        "variant_id",
        "controller_mode",
        "limits_enabled",
        "output_path",
        "event_indices",
        "measured_deltas",
    ):
        _pre(key in payload, f"missing required field: {key!r}")
    sig = payload.get("artifact_sha256")
    _pre(isinstance(sig, str) and bool(_HEX64_RE.match(sig)), "artifact_sha256 64-hex")
    _pre(sig == _artifact_digest(payload), "artifact_sha256 verification failed")
    rebuilt = evaluate_variant_against_anchor(
        variant_id=payload["variant_id"],
        controller_mode=payload["controller_mode"],
        limits_enabled=payload["limits_enabled"],
        output_path=payload["output_path"],
        event_indices=payload["event_indices"],
        measured_deltas=payload["measured_deltas"],
        tolerance_profile=tolerance_profile,
        anchor_path=anchor_path,
    )
    _pre(payload.get("passed") is rebuilt.passed, "forged passed verdict rejected")
    _pre(list(rebuilt.violations) == payload.get("violations"), "forged violations")
