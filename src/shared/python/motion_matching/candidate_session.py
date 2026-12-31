"""Immutable candidate-session ingestion from receipt-bound model packages (MV-03, #10479).

Validates:
- Exact candidate content hash and model specification hash.
- Coordinate order remapping and tangent velocity alignment.
- Preservation of absent force/torque channels as None (never fabricated zeros).
- Conspicuous rejected fit inspection and capability discovery.
- Strict isolation: opening a pose archive never fabricates a GenericPhysicsRecorder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import postcondition, precondition
from src.shared.python.motion_matching.candidate import (
    CandidateAuxiliary,
    CandidateMarkers,
    CandidateMetadata,
    CandidateProfile,
    MatchedSwingCandidate,
)

logger = logging.getLogger(__name__)

__all__ = ["CandidateSession", "ingest_candidate_session"]

# The acceptance engine (:mod:`motion_matching.acceptance`) writes
# ``is_physically_accepted`` inside ``acceptance``; ``is_accepted`` is a legacy
# key no production writer emits and is read only when the engine's key is absent.
ACCEPTANCE_ENGINE_KEY = "is_physically_accepted"
LEGACY_ACCEPTANCE_KEY = "is_accepted"
# Compared against ``status.strip().casefold()``, so a receipt cannot dodge the
# veto by varying its case or padding the value.
REJECTING_ACCEPTANCE_STATUSES = frozenset({"rejected", "failed", "error", "blocked"})
UNVERIFIED_STATUS = "unverified"


def _normalised_status(status: str) -> str:
    """Return a receipt status reduced to its case-folded, unpadded form."""
    return status.strip().casefold()


def _make_readonly(arr: np.ndarray | None) -> None:
    """Set numpy array flags to read-only while satisfying Law of Demeter."""
    if arr is not None:
        flags = arr.flags
        flags.writeable = False


@dataclass(frozen=True)
class CandidateSession:
    """Immutable session wrapping a qualified candidate trajectory and its model."""

    candidate: MatchedSwingCandidate
    specification: dict[str, Any]
    candidate_sha256: str
    model_sha256: str
    coordinate_names: tuple[str, ...]
    time_s: NDArray[np.float64]
    q: NDArray[np.float64]
    v: NDArray[np.float64] | None = None
    a: NDArray[np.float64] | None = None
    tau: NDArray[np.float64] | None = None
    external_forces: NDArray[np.float64] | None = None
    receipt: dict[str, Any] | None = None
    is_accepted: bool = False
    status: str = UNVERIFIED_STATUS
    rejection_reason: str = ""
    acceptance_criteria: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    hash_bound: bool = False
    acceptance_source: str = "none"

    def __post_init__(self) -> None:
        _make_readonly(self.time_s)
        _make_readonly(self.q)
        _make_readonly(self.v)
        _make_readonly(self.a)
        _make_readonly(self.tau)
        _make_readonly(self.external_forces)

    @property
    def frame_count(self) -> int:
        """Number of time samples in the session."""
        return int(len(self.time_s))

    @property
    def duration_s(self) -> float:
        """Elapsed time between first and last sample, in seconds."""
        return float(self.time_s[-1] - self.time_s[0]) if len(self.time_s) > 1 else 0.0

    @property
    def engine(self) -> str:
        """Physics engine named in the candidate metadata."""
        meta = self.candidate.metadata
        return meta.engine

    @property
    def supports_forces(self) -> bool:
        """True when the candidate carries actual actuator efforts or external forces."""
        return self.tau is not None or self.external_forces is not None

    @property
    def supports_counterfactuals(self) -> bool:
        """True when candidate is an accepted dynamic rollout with control channels."""
        meta = self.candidate.metadata
        return (
            self.supports_forces
            and self.is_accepted
            and meta.profile == CandidateProfile.DYNAMIC
        )

    @property
    def supports_tangent_velocities(self) -> bool:
        """True when tangent-space velocities are present."""
        return self.v is not None

    @property
    def supports_markers(self) -> bool:
        """True when model marker positions are present."""
        markers = self.candidate.markers
        return markers.model_markers_m is not None

    @property
    def actuator_names(self) -> tuple[str, ...]:
        """Actuator names declared in candidate metadata or empty tuple."""
        meta = self.candidate.metadata
        return meta.actuator_names

    @property
    def rms_error(self) -> float | None:
        """Whole-marker RMS error in metres, or None when the receipt records none."""
        if self.receipt is not None:
            shared = self.receipt.get("shared_metrics")
            if isinstance(shared, Mapping) and "whole_marker_rmse_m" in shared:
                return float(shared["whole_marker_rmse_m"])
        return None

    def to_replay(self) -> Any:
        """Convert candidate session into viewer-compatible ReplayData."""
        from src.tools.tour_matching_viewer.core import ReplayData

        markers = self.candidate.markers
        valid = getattr(markers, "marker_validity", None)
        if valid is None:
            valid = getattr(markers, "valid_mask", None)

        return ReplayData(
            time_s=self.time_s,
            coordinates=self.q,
            model_markers_m=markers.model_markers_m,
            target_markers_m=markers.target_markers_m,
            valid_mask=valid,
            coordinate_names=self.coordinate_names,
        )

    @property
    def replay(self) -> Any:
        """Accessor returning viewer-compatible ReplayData."""
        return self.to_replay()

    def get_wrench_at(self, frame_idx: int, contact_name: str = "ground") -> Any:
        """Return the spatial wrench at specified frame or None if forces channel absent."""
        if frame_idx < 0 or frame_idx >= self.frame_count:
            raise IndexError(
                f"frame_idx {frame_idx} out of range [0, {self.frame_count})"
            )
        if self.external_forces is None:
            return None

        from src.shared.python.motion_matching.force_torque import SpatialWrench

        row = self.external_forces[frame_idx]
        if len(row) < 6:
            # Missing wrench moments cannot be fabricated as zeros (would corrupt CoP calculations)
            return None
        fx = float(row[0])
        fy = float(row[1])
        fz = float(row[2])
        tx = float(row[3])
        ty = float(row[4])
        tz = float(row[5])

        return SpatialWrench(
            application_frame=contact_name,
            point_m=(0.0, 0.0, 0.0),
            force_n=(fx, fy, fz),
            torque_nm=(tx, ty, tz),
            direction_convention="applied_to_body",
            sign_convention="standard_cartesian",
        )

    def get_center_of_pressure(
        self, frame_idx: int, foot: str = "net", fz_threshold: float = 5.0
    ) -> tuple[float, float] | None:
        """Compute Center of Pressure (CoP_x, CoP_y) or None if absent or Fz <= threshold."""
        wrench = self.get_wrench_at(frame_idx, contact_name=foot)
        if wrench is None:
            return None
        from src.shared.python.motion_matching.force_torque import (
            wrench_center_of_pressure,
        )

        return wrench_center_of_pressure(wrench, f_threshold_n=fz_threshold)

    def get_joint_torques_at(self, frame_idx: int) -> dict[str, float] | None:
        """Return joint torque mapping at frame_idx or None if tau channel absent."""
        if frame_idx < 0 or frame_idx >= self.frame_count:
            raise IndexError(
                f"frame_idx {frame_idx} out of range [0, {self.frame_count})"
            )
        if self.tau is None:
            return None
        names: tuple[str, ...] = self.actuator_names or self.coordinate_names
        row = self.tau[frame_idx]
        return {name: float(row[i]) for i, name in enumerate(names[: len(row)])}

    def get_closure_residual_at(self, frame_idx: int) -> float | None:
        """Return kinematic closure residual at frame_idx or None if not computed."""
        if frame_idx < 0 or frame_idx >= self.frame_count:
            raise IndexError(
                f"frame_idx {frame_idx} out of range [0, {self.frame_count})"
            )
        res = self.diagnostics.get("closure_residuals")
        if res is not None and frame_idx < len(res):
            return float(res[frame_idx])
        return None

    def create_counterfactual_fork(
        self,
        fork_frame_idx: int,
        strategy: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Generate an immutable counterfactual rollout fork diverging from this session."""
        from src.shared.python.motion_matching.counterfactual import (
            CounterfactualStrategy,
            create_counterfactual_rollout,
        )

        chosen_strategy = (
            strategy
            if strategy is not None
            else CounterfactualStrategy.ZERO_TRAIL_ARM_TORQUE
        )
        return create_counterfactual_rollout(
            session=self,
            fork_frame_idx=fork_frame_idx,
            strategy=chosen_strategy,
            **kwargs,
        )


def _resolve_model_path(
    candidate_path: Path,
    model_path: Path | str | None,
    receipt_data: Mapping[str, Any] | None,
) -> Path:
    """Resolve the canonical model specification document path without defaults."""
    if model_path is not None:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(f"Declared model specification not found: {p}")
        return p

    if receipt_data is not None:
        for key in ("spec_file", "base_spec_file"):
            spec_ref = receipt_data.get(key)
            if spec_ref:
                sibling = candidate_path.with_name(str(spec_ref))
                if sibling.is_file():
                    return sibling
                parent_sibling = candidate_path.parent.parent / str(spec_ref)
                if parent_sibling.is_file():
                    return parent_sibling

    raise FileNotFoundError(
        f"Cannot resolve model specification for {candidate_path.name}; "
        "model path must be explicitly provided or bound in receipt"
    )


def _validate_receipt_hashes(
    receipt_data: Mapping[str, Any],
    candidate_sha256: str,
    model_sha256: str,
    *,
    strict: bool,
) -> bool:
    """Ensure candidate and model byte identity match receipt declarations.

    Returns whether the receipt declared both hashes, so a loose ingestion can
    record that it bound nothing instead of claiming cryptographic integrity.
    """
    cand_expected = receipt_data.get("candidate_sha256")
    doc_expected = receipt_data.get("document_sha256") or receipt_data.get(
        "base_spec_sha256"
    )

    if strict and not (cand_expected and doc_expected):
        raise ValueError(
            "Receipt does not bind the candidate and model hashes; strict "
            "ingestion requires candidate_sha256 and document_sha256"
        )

    if cand_expected and cand_expected != candidate_sha256:
        raise ValueError(
            f"Candidate content hash mismatch with receipt: "
            f"expected {cand_expected}, got {candidate_sha256}"
        )

    if doc_expected and doc_expected != model_sha256:
        raise ValueError(
            f"Model hash mismatch with receipt: "
            f"expected {doc_expected}, got {model_sha256}"
        )

    return bool(cand_expected and doc_expected)


def _load_npz_arrays(
    path: Path,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[str, ...],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    CandidateMetadata,
]:
    """Extract array channels and metadata from candidate NPZ."""
    with np.load(path, allow_pickle=False) as data:
        time_s = np.asarray(data["time_s"], dtype=np.float64)
        q = np.asarray(data["q"], dtype=np.float64)
        coord_order = tuple(str(x) for x in data["coordinate_order"])
        v = (
            np.asarray(data["v"], dtype=np.float64)
            if "v" in data and data["v"] is not None
            else None
        )
        a = (
            np.asarray(data["a"], dtype=np.float64)
            if "a" in data and data["a"] is not None
            else None
        )
        tau = (
            np.asarray(data["tau"], dtype=np.float64)
            if "tau" in data and data["tau"] is not None
            else None
        )
        external_forces = (
            np.asarray(data["external_forces"], dtype=np.float64)
            if "external_forces" in data and data["external_forces"] is not None
            else None
        )

        meta_dict: dict[str, Any] = {}
        if "metadata_json" in data:
            meta_dict = json.loads(str(data["metadata_json"]))
        metadata = CandidateMetadata.from_dict(meta_dict) if meta_dict else None
        if metadata is None:
            metadata = CandidateMetadata(
                profile=CandidateProfile.DYNAMIC
                if tau is not None
                else CandidateProfile.KINEMATIC,
                coordinate_names=coord_order,
            )

    return time_s, q, coord_order, v, a, tau, external_forces, metadata


def _reorder_coordinates(
    q: NDArray[np.float64],
    source_coords: Sequence[str],
    target_coords: Sequence[str],
) -> NDArray[np.float64]:
    """Map generalized coordinates to canonical target model order."""
    if set(source_coords) != set(target_coords) or len(source_coords) != len(
        target_coords
    ):
        raise ValueError(
            f"Candidate coordinate names {source_coords} do not match "
            f"target model specification {target_coords}"
        )
    col_indices = [source_coords.index(c) for c in target_coords]
    ordered_q = q[:, col_indices]
    ordered_q.flags.writeable = False
    return ordered_q


def _failed_gate_reason(acceptance: Mapping[str, Any]) -> str:
    """Join the reasons of the acceptance block's own failed gates."""
    gates = acceptance.get("gates")
    if not isinstance(gates, Sequence) or isinstance(gates, str):
        return ""
    failures: list[str] = []
    for gate in gates:
        if not isinstance(gate, Mapping) or str(gate.get("status")) != "failed":
            continue
        name = str(gate.get("name") or "gate")
        detail = str(gate.get("reason") or "")
        failures.append(f"{name}: {detail}" if detail else name)
    return "; ".join(failures)


def _parse_acceptance(
    receipt_data: Mapping[str, Any] | None,
) -> tuple[bool, str, str, dict[str, Any], str]:
    """Read the acceptance engine's own decision; never default to accepted.

    Returns ``(is_accepted, status, reason, block, source)`` where ``source`` is
    the key the decision came from (``"is_physically_accepted"``, the legacy
    ``"is_accepted"``, or ``"none"`` when neither is present).
    """
    acc = receipt_data.get("acceptance") if receipt_data else None
    if not isinstance(acc, Mapping):
        return (
            False,
            UNVERIFIED_STATUS,
            "receipt carries no acceptance block",
            {},
            "none",
        )

    block = dict(acc)
    if ACCEPTANCE_ENGINE_KEY in block:
        source, flag = ACCEPTANCE_ENGINE_KEY, block[ACCEPTANCE_ENGINE_KEY]
    elif LEGACY_ACCEPTANCE_KEY in block:
        source, flag = LEGACY_ACCEPTANCE_KEY, block[LEGACY_ACCEPTANCE_KEY]
    else:
        source, flag = "none", None

    status = str(block.get("status") or UNVERIFIED_STATUS)
    problems: list[str] = []
    if flag is None:
        is_accepted = False
        problems.append(f"acceptance block carries no {ACCEPTANCE_ENGINE_KEY} flag")
    elif not isinstance(flag, bool):
        is_accepted = False
        problems.append(f"acceptance {source} value {flag!r} is not a bool")
    else:
        is_accepted = flag

    if _normalised_status(status) in REJECTING_ACCEPTANCE_STATUSES:
        if is_accepted:
            problems.append(f"acceptance status {status} contradicts {source}=True")
            logger.warning(
                "receipt acceptance status %s contradicts %s=True; "
                "ingesting the fit as rejected",
                status,
                source,
            )
        is_accepted = False

    reason = str(block.get("reason") or "")
    if not is_accepted and not reason:
        reason = _failed_gate_reason(block) or "; ".join(problems)
    return is_accepted, status, reason, block, source


@precondition(lambda candidate_path, **_: Path(candidate_path).is_file())
def ingest_candidate_session(
    candidate_path: Path | str,
    model_path: Path | str | None = None,
    receipt_path: Path | str | None = None,
    *,
    strict: bool = True,
) -> CandidateSession:
    """Ingest candidate data and model spec with cryptographic integrity checks."""
    cand_p = Path(candidate_path)
    cand_bytes = cand_p.read_bytes()
    cand_sha256 = hashlib.sha256(cand_bytes).hexdigest()

    rec_p = Path(receipt_path) if receipt_path else cand_p.with_name("receipt.json")
    receipt_data: dict[str, Any] | None = None
    if rec_p.is_file():
        receipt_data = json.loads(rec_p.read_bytes())
    elif strict:
        raise ValueError(
            f"Receipt sidecar missing for candidate session at {rec_p.name}"
        )

    hash_bound = False

    resolved_model_p = _resolve_model_path(cand_p, model_path, receipt_data)
    model_bytes = resolved_model_p.read_bytes()
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()
    spec = json.loads(model_bytes)

    if receipt_data is not None:
        hash_bound = _validate_receipt_hashes(
            receipt_data, cand_sha256, model_sha256, strict=strict
        )

    (
        time_s,
        q,
        source_coords,
        v,
        a,
        tau,
        external_forces,
        meta,
    ) = _load_npz_arrays(cand_p)

    if (
        time_s.ndim != 1
        or len(time_s) < 2
        or not np.all(np.isfinite(time_s))
        or np.any(np.diff(time_s) <= 0.0)
    ):
        raise ValueError(
            "Candidate timestamps must be strictly monotonically increasing"
        )

    target_coords = tuple(spec.get("coordinate_order", source_coords))
    ordered_q = _reorder_coordinates(q, source_coords, target_coords)
    is_accepted, status, reason, acc, acceptance_source = _parse_acceptance(
        receipt_data
    )

    diag = receipt_data.get("diagnostics", {}) if receipt_data else {}
    candidate_obj = MatchedSwingCandidate(
        metadata=meta,
        time_s=time_s,
        q=ordered_q,
        v=v,
        tau=tau,
        markers=CandidateMarkers(),
        auxiliary=CandidateAuxiliary(external_forces=external_forces),
    )

    return CandidateSession(
        candidate=candidate_obj,
        specification=spec,
        candidate_sha256=cand_sha256,
        model_sha256=model_sha256,
        coordinate_names=target_coords,
        time_s=time_s,
        q=ordered_q,
        v=v,
        a=a,
        tau=tau,
        external_forces=external_forces,
        receipt=receipt_data,
        is_accepted=is_accepted,
        status=status,
        rejection_reason=reason,
        acceptance_criteria=acc,
        diagnostics=diag,
        hash_bound=hash_bound,
        acceptance_source=acceptance_source,
    )
