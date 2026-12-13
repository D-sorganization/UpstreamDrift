"""HRG-H3 retention grip (#13191): topology, gate, pair law, replay gate."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.shared.python.contracts import ensure, require

__all__ = [
    "EnergyConservationError",
    "FullBodyV2HandTopology",
    "GripContactContractError",
    "GripTopologyError",
    "PairContactParams",
    "PairContactResult",
    "PairContactState",
    "PalmThumbPadSpec",
    "PreStartGateError",
    "PreStartGateReceipt",
    "ReplayFrame",
    "RetentionBoundError",
    "RetentionGripSpec",
    "RetentionReplayReport",
    "WeldedGripDocumentError",
    "compute_retention_spec_sha256",
    "evaluate_pair_contact",
    "evaluate_palm_thumb_retention",
    "reduce_club_origin_wrench",
    "require_prestart_gate_cleared",
    "run_retention_forward_replay",
    "verify_energy_conservation",
]


class GripTopologyError(ValueError):
    """Invalid full-body-v2 hand topology."""


class WeldedGripDocumentError(GripTopologyError):
    """Document/spec still binds a hand to the club with a rigid weld."""


class PreStartGateError(GripTopologyError):
    """D3/D4/Q1 (#13174/#13176/#13177) receipt missing or not green."""


class GripContactContractError(ValueError):
    """Pair-contact or replay input violates its DbC preconditions."""


class RetentionBoundError(GripContactContractError):
    """Closure residual or dynamics marker RMS exceeds its bound."""


class EnergyConservationError(GripContactContractError):
    """Replay violates energy conservation or passive dissipation."""


def _scalar(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.floating)
    ):
        raise GripContactContractError(f"{name} must be a finite non-bool number")
    out = float(value)
    if not math.isfinite(out):
        raise GripContactContractError(f"{name} must be finite")
    return out + 0.0  # normalize -0.0


def _vec3(value: object, name: str) -> np.ndarray:
    if isinstance(value, (bool, np.bool_)):
        raise GripContactContractError(f"{name} must be a finite shape-(3,) vector")
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise GripContactContractError(f"{name} must be a finite shape-(3,) vector")
    return arr.copy()


@dataclass(frozen=True)
class PreStartGateReceipt:
    d3_13174_passed: bool
    d4_13176_passed: bool
    q1_13177_passed: bool
    gate_digest_sha256: str


def require_prestart_gate_cleared(receipt: PreStartGateReceipt) -> bool:
    """Fail closed unless every D3/D4/Q1 flag is literally True with a digest."""
    digest = getattr(receipt, "gate_digest_sha256", None)
    cleared = (
        isinstance(receipt, PreStartGateReceipt)
        and receipt.d3_13174_passed is True
        and receipt.d4_13176_passed is True
        and receipt.q1_13177_passed is True
        and isinstance(digest, str)
        and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
    )
    if not cleared:
        raise PreStartGateError("D3/D4/Q1 (#13174/#13176/#13177) gate not cleared")
    require(cleared, "pre-start gate must be cleared")
    return True


@dataclass(frozen=True)
class FullBodyV2HandTopology:
    model_version: str
    lead_hand_body: str
    trail_hand_body: str
    club_grip_body: str

    def __post_init__(self) -> None:
        names = (self.lead_hand_body, self.trail_hand_body, self.club_grip_body)
        if (
            self.model_version != "full-body-v2"
            or len(set(names)) != 3
            or not all(names)
        ):
            raise GripTopologyError(f"invalid full-body-v2 topology: {names!r}")


@dataclass(frozen=True)
class PairContactParams:
    k_n: float
    c_n: float
    k_t: float
    c_t: float
    mu: float
    pair_kind: str = "hand_club"

    def __post_init__(self) -> None:
        vals = {
            n: _scalar(getattr(self, n), n) for n in ("k_n", "c_n", "k_t", "c_t", "mu")
        }
        if (
            vals["k_n"] <= 0.0
            or vals["mu"] <= 0.0
            or min(vals["c_n"], vals["k_t"], vals["c_t"]) < 0.0
        ):
            raise GripContactContractError("require k_n>0, mu>0, c_n/k_t/c_t>=0")
        if self.pair_kind not in {"hand_club", "hand_hand"}:
            raise GripContactContractError(f"unknown pair_kind {self.pair_kind!r}")
        for name, val in vals.items():
            object.__setattr__(self, name, val)

    @property
    def include_in_club_wrench(self) -> bool:
        return self.pair_kind == "hand_club"


@dataclass(frozen=True)
class PairContactState:
    penetration_m: float
    normal_unit: np.ndarray
    rel_vel_mps: np.ndarray
    tangential_disp_m: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "penetration_m", _scalar(self.penetration_m, "penetration_m")
        )
        for name in ("normal_unit", "rel_vel_mps", "tangential_disp_m"):
            object.__setattr__(self, name, _vec3(getattr(self, name), name))
        if abs(float(np.linalg.norm(self.normal_unit)) - 1.0) > 1e-9:
            raise GripContactContractError(
                "normal_unit must be unit length within 1e-9"
            )


@dataclass(frozen=True)
class PairContactResult:
    normal_force_n: float
    tangential_force_n: np.ndarray
    is_slipping: bool
    force_world_n: np.ndarray


@dataclass(frozen=True)
class PalmThumbPadSpec:
    hand_body: str
    pad_kind: str
    preload_depth_m: float = 0.0
    max_closure_m: float = 0.001

    def __post_init__(self) -> None:
        if self.hand_body not in {"LHand", "RHand"} or not self.pad_kind:
            raise GripContactContractError("pad requires LHand|RHand and a pad_kind")
        object.__setattr__(
            self, "preload_depth_m", _scalar(self.preload_depth_m, "preload_depth_m")
        )
        object.__setattr__(
            self, "max_closure_m", _scalar(self.max_closure_m, "max_closure_m")
        )
        if self.preload_depth_m < 0.0 or self.max_closure_m <= 0.0:
            raise GripContactContractError("require preload>=0 and max_closure>0")


@dataclass(frozen=True)
class RetentionGripSpec:
    topology: FullBodyV2HandTopology
    hand_club_contact: PairContactParams
    hand_hand_contact: PairContactParams
    palm_thumb_pads: tuple[PalmThumbPadSpec, ...] = ()
    grip_mode: str = "retention_palm_thumb"
    weld_constraints: int = 0


def compute_retention_spec_sha256(spec: RetentionGripSpec, document_xml: str) -> str:
    """Domain-separated digest; refuses welded documents and fused hands."""
    if not isinstance(spec, RetentionGripSpec) or not isinstance(
        spec.topology, FullBodyV2HandTopology
    ):
        raise GripTopologyError("retention spec requires FullBodyV2HandTopology")
    if not isinstance(document_xml, str) or not document_xml.strip():
        raise GripTopologyError("document_xml must be a non-empty string")
    if (
        spec.grip_mode == "rigid_weld"
        or int(spec.weld_constraints or 0) > 0
        or "<weld" in document_xml
        or "rigid_weld" in document_xml
    ):
        raise WeldedGripDocumentError("rigid grip weld refused; use retention contact")
    payload = {
        "model_version": spec.topology.model_version,
        "lead_hand_body": spec.topology.lead_hand_body,
        "trail_hand_body": spec.topology.trail_hand_body,
        "club_grip_body": spec.topology.club_grip_body,
        "grip_mode": spec.grip_mode,
        "pair_contact_params": {
            "hand_club": asdict(spec.hand_club_contact),
            "hand_hand": asdict(spec.hand_hand_contact),
        },
        "palm_thumb_pad_specs": [asdict(p) for p in spec.palm_thumb_pads],
    }
    digest = hashlib.sha256(
        f"hrg-h3:retention-v1:{json.dumps(payload, sort_keys=True)}".encode()
    ).hexdigest()
    ensure(len(digest) == 64, "spec digest must be 64 hex chars")
    return digest


def evaluate_pair_contact(
    params: PairContactParams, state: PairContactState
) -> PairContactResult:
    """Fn>=0 unilateral law; tangential force clamped to the Coulomb cone."""
    if not isinstance(params, PairContactParams) or not isinstance(
        state, PairContactState
    ):
        raise GripContactContractError(
            "evaluate_pair_contact requires PairContactParams/State"
        )
    if state.penetration_m <= 0.0:
        result = PairContactResult(0.0, np.zeros(3), False, np.zeros(3))
    else:
        n = state.normal_unit
        fn = max(
            0.0,
            params.k_n * state.penetration_m
            - params.c_n * float(state.rel_vel_mps @ n),
        )
        vt = state.rel_vel_mps - float(state.rel_vel_mps @ n) * n
        trial = -params.k_t * state.tangential_disp_m - params.c_t * vt
        norm, cap = float(np.linalg.norm(trial)), params.mu * fn
        slipping = fn > 0.0 and norm > cap + 1e-12
        ft = trial * (cap / norm) if slipping else (trial if fn > 0.0 else np.zeros(3))
        result = PairContactResult(fn, ft, bool(slipping), ft + fn * n)
    ensure(result.normal_force_n >= 0.0, "normal force must be non-adhesive")
    return result


def reduce_club_origin_wrench(contacts: Any, club_origin_world: object) -> np.ndarray:
    """Net [force, torque] at club origin over hand-club pairs only."""
    origin = _vec3(club_origin_world, "club_origin_world")
    force, torque = np.zeros(3), np.zeros(3)
    for contact in contacts:  # type: ignore[union-attr]
        if not isinstance(contact, dict) or contact.get("pair_kind") not in {
            "hand_club",
            "hand_hand",
        }:
            raise GripContactContractError(
                "each contact declares pair_kind hand_club|hand_hand"
            )
        include = contact.get("include_in_club_wrench")
        if contact["pair_kind"] == "hand_hand" and include is not False:
            raise GripContactContractError(
                "hand_hand pairs must have include_in_club_wrench is False"
            )
        if contact["pair_kind"] == "hand_club" and include is not True:
            raise GripContactContractError(
                "hand_club pairs must have include_in_club_wrench is True"
            )
        if include:
            f = _vec3(contact.get("force_world"), "force_world")
            force = force + f
            torque = torque + np.cross(
                _vec3(contact.get("pos_world"), "pos_world") - origin, f
            )
    return np.concatenate([force, torque])


@dataclass(frozen=True)
class ReplayFrame:
    time_s: float
    pad_closure_errors_m: dict[str, float]
    dyn_markers_m: np.ndarray
    ref_markers_m: np.ndarray
    kinetic_energy_j: float
    potential_energy_j: float
    pad_elastic_energy_j: float
    ext_work_step_j: float
    damp_work_step_j: float
    fric_work_step_j: float

    def __post_init__(self) -> None:
        for name in (
            "time_s",
            "kinetic_energy_j",
            "potential_energy_j",
            "pad_elastic_energy_j",
            "ext_work_step_j",
            "damp_work_step_j",
            "fric_work_step_j",
        ):
            object.__setattr__(self, name, _scalar(getattr(self, name), name))
        clean = {
            str(k): _scalar(v, "pad_closure_errors_m")
            for k, v in self.pad_closure_errors_m.items()
        }
        object.__setattr__(self, "pad_closure_errors_m", clean)
        for name in ("dyn_markers_m", "ref_markers_m"):
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1:] != (3,) or not np.all(np.isfinite(arr)):
                raise GripContactContractError(f"{name} must be a finite (M,3) array")
            object.__setattr__(self, name, arr.copy())
        if self.dyn_markers_m.shape != self.ref_markers_m.shape:
            raise GripContactContractError("dyn/ref marker shapes must match")


@dataclass(frozen=True)
class RetentionReplayReport:
    passed: bool
    max_closure_residual_m: float
    dynamics_marker_rms_m: float
    energy_drift_rel: float
    dissipation_work_j: float


def _energy(frames: list[ReplayFrame]) -> tuple[float, float]:
    def total(f: ReplayFrame) -> float:
        return f.kinetic_energy_j + f.potential_energy_j + f.pad_elastic_energy_j

    w_ext = sum(f.ext_work_step_j for f in frames)
    w_damp = sum(f.damp_work_step_j for f in frames)
    w_fric = sum(f.fric_work_step_j for f in frames)
    drift = total(frames[-1]) - total(frames[0]) - w_ext - w_damp - w_fric
    return abs(drift) / max(abs(total(frames[0])), abs(w_ext), 1.0), w_damp + w_fric


def verify_energy_conservation(
    frames: list[ReplayFrame], tol_energy: float = 1e-3
) -> float:
    """Relative energy drift; raises on drift or positive dissipation work."""
    if len(frames) < 2 or not all(isinstance(f, ReplayFrame) for f in frames):
        raise GripContactContractError(
            "verify_energy_conservation requires >=2 ReplayFrames"
        )
    drift_rel, dissipation = _energy(frames)
    if dissipation > 1e-12 or drift_rel > _scalar(tol_energy, "tol_energy"):
        raise EnergyConservationError(
            f"energy drift_rel={drift_rel:.3e} dissipation={dissipation:.3e}"
        )
    return drift_rel


def evaluate_palm_thumb_retention(
    spec: RetentionGripSpec, frames: list[ReplayFrame], tol_energy: float = 1e-3
) -> RetentionReplayReport:
    """Closure/RMS/energy report; bounds raising lives in the replay gate."""
    closure = max(
        (abs(v) for f in frames for v in f.pad_closure_errors_m.values()), default=0.0
    )
    sq = sum(float(np.sum((f.dyn_markers_m - f.ref_markers_m) ** 2)) for f in frames)
    count = sum(f.dyn_markers_m.size // 3 for f in frames)
    rms = math.sqrt(sq / count) if count else 0.0
    drift_rel, dissipation = _energy(frames)
    cap = min((float(p.max_closure_m) for p in spec.palm_thumb_pads), default=0.001)
    passed = (
        closure <= min(0.001, cap)
        and rms <= 0.020
        and drift_rel <= tol_energy
        and dissipation <= 1e-12
    )
    return RetentionReplayReport(bool(passed), closure, rms, drift_rel, dissipation)


def run_retention_forward_replay(
    spec: RetentionGripSpec,
    gate: PreStartGateReceipt,
    frames: list[ReplayFrame],
    dt_s: float,
    tol_energy: float = 1e-3,
) -> RetentionReplayReport:
    """Deterministic replay gate: bounds fail closed, then energy conservation."""
    require_prestart_gate_cleared(gate)
    if (
        not isinstance(spec, RetentionGripSpec)
        or len(frames) < 2
        or not all(isinstance(f, ReplayFrame) for f in frames)
    ):
        raise GripContactContractError(
            "run_retention_forward_replay requires spec and >=2 ReplayFrames"
        )
    if _scalar(dt_s, "dt_s") <= 0.0:
        raise GripContactContractError("dt_s must be > 0")
    report = evaluate_palm_thumb_retention(spec, frames, tol_energy)
    if report.max_closure_residual_m > 0.001 or report.dynamics_marker_rms_m > 0.020:
        raise RetentionBoundError(
            f"closure={report.max_closure_residual_m:.3e} rms={report.dynamics_marker_rms_m:.3e}"
        )
    verify_energy_conservation(frames, tol_energy)
    ensure(report.passed, "retention replay must pass")
    return report
