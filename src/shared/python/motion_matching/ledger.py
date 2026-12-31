"""Matched-swing run ledger and evidence scanner (MS-02, #10323).

Discovers, classifies, and indexes all execution receipts across evidence trees
into a single browsable index saved at ``reports/matched_swing_ledger.json``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from src.shared.python.contracts import postcondition, precondition
from .ledger_schema import ArtefactPaths, Ledger, LedgerRow, SharedMetrics

__all__ = [
    "DEFAULT_ROOTS",
    "NON_SWING_RECEIPT_SCHEMAS",
    "Ledger",
    "LedgerRow",
    "SharedMetrics",
    "ArtefactPaths",
    "classify_receipt",
    "default_ledger_path",
    "derive_candidate_verdict",
    "extract_acceptance",
    "extract_artefacts",
    "extract_candidate_sha",
    "extract_horizon_s",
    "extract_metrics",
    "find_repo_root",
    "scan",
    "scan_candidate_packages",
]

DEFAULT_ROOTS: tuple[Path, ...] = (
    Path("docs/development/full_body_models/evidence"),
    Path("docs/development/simscape_tour_matching/native_evidence"),
    Path("docs/development/opensim_tour_matching/evidence"),
    Path("docs/plans/tour_baselines/evidence"),
    Path("artifacts/tour_baselines"),
    Path("evidence"),
)

#: Receipt schemas that record something other than a matched-swing execution
#: (e.g. a MATLAB unit-test run of an appearance file). They carry no swing
#: metrics or verdicts, so indexing them would only add unclassified rows.
NON_SWING_RECEIPT_SCHEMAS: frozenset[str] = frozenset(
    {
        "simscape-appearance-receipt/v1",
        "simscape-appearance-render-receipt/v1",
    }
)


def default_ledger_path(repo_root: Path | None = None) -> Path:
    """Return canonical path for reports/matched_swing_ledger.json."""
    root = repo_root or _find_repo_root()
    return root / "reports" / "matched_swing_ledger.json"


def _find_repo_root(start: Path | None = None) -> Path:
    """Find the root directory of the repository."""
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / ".git").exists() or (
            (parent / "docs").is_dir()
            and (parent / "src").is_dir()
            and (parent / "pyproject.toml").is_file()
        ):
            return parent
    return Path.cwd()


find_repo_root = _find_repo_root


def _compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of file contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_metric_value(data: Mapping[str, Any], *keys: str) -> float | None:
    """Recursively search for a numeric metric across known receipt blocks."""
    for key in keys:
        if key in data:
            val = data[key]
            if isinstance(val, (int, float)) and not math.isnan(val):
                return float(val)
    for sub in (
        "shared_metrics",
        "restart_uninterrupted_metrics",
        "zero_displacement_parity",
        "dynamics",
        "ik",
        "forward_rollout",
        "calibrated",
    ):
        nested = data.get(sub)
        if isinstance(nested, Mapping):
            res = _extract_metric_value(nested, *keys)
            if res is not None:
                return res
    return None


def extract_metrics(data: Mapping[str, Any]) -> SharedMetrics:
    """Extract the five comparison metrics and the FD phase split."""
    whole = _extract_metric_value(
        data, "whole_marker_rmse_m", "whole_rms_m", "marker_rms_m"
    )
    early = _extract_metric_value(data, "early_marker_rmse_m", "early_rms_m")
    terminal = _extract_metric_value(data, "terminal_marker_rmse_m", "terminal_rms_m")
    club = _extract_metric_value(
        data, "club_marker_rmse_m", "club_cluster_rms_m", "clubhead_terminal_rmse_m"
    )

    yaw = _extract_metric_value(data, "pelvis_yaw_rmse_rad")
    if yaw is None:
        deg = _extract_metric_value(data, "pelvis_yaw_diff_deg")
        if deg is not None:
            yaw = math.radians(abs(deg))
    phase = (data.get("dynamics") or {}).get("fd_phase") or {}
    return SharedMetrics(
        fd_address_to_impact_rmse_m=_extract_metric_value(
            phase, "fd_rms_address_to_impact_m"
        ),
        fd_after_impact_rmse_m=_extract_metric_value(phase, "fd_rms_after_impact_m"),
        whole_marker_rmse_m=whole,
        early_marker_rmse_m=early,
        terminal_marker_rmse_m=terminal,
        club_marker_rmse_m=club,
        pelvis_yaw_rmse_rad=yaw,
    )


def extract_candidate_sha(data: Mapping[str, Any]) -> str | None:
    """Extract candidate SHA or commit hash identifying the model/fit run."""
    for key in (
        "candidate_sha256",
        "candidate_sha",
        "returned_sha256",
        "config_sha256",
        "bundle_sha256",
        "calibrated_model_sha256",
        "scaled_model_sha256",
        "model_sha256",
        "spec_sha256",
        "git_commit",
        "commit",
    ):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    outputs = data.get("outputs")
    if isinstance(outputs, Mapping):
        for k in ("calibrated_model_sha256", "scaled_model_sha256", "ik_npz_sha256"):
            v = outputs.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None


def extract_horizon_s(data: Mapping[str, Any]) -> float | None:
    """Extract evaluation horizon or trajectory duration in seconds."""
    for key in ("horizon_s", "duration_s"):
        val = data.get(key)
        if isinstance(val, (int, float)) and not math.isnan(val):
            return float(val)
    for sub in ("dynamics", "forward_rollout"):
        nested = data.get(sub)
        if isinstance(nested, Mapping):
            for k in ("duration_s", "horizon_s", "sim_duration_s"):
                v = nested.get(k)
                if isinstance(v, (int, float)) and not math.isnan(v):
                    return float(v)
    # `elapsed_s` is solver wall-clock time, never a trajectory horizon (#10960 P1-8).
    frames = None
    if isinstance(data.get("ik"), Mapping) and "frames" in data["ik"]:
        frames = data["ik"]["frames"]
    elif "total_frames" in data:
        frames = data["total_frames"]
    elif "frames" in data and isinstance(data["frames"], (int, float)):
        frames = data["frames"]
    if frames and isinstance(frames, (int, float)) and frames > 1:
        rate = data.get("rate_hz", 360.0)
        return round((float(frames) - 1.0) / float(rate), 4)
    return None


_ENGINE_CANDIDATES = ("mujoco", "drake", "pinocchio", "simscape", "opensim")


def _engine_from_path(rel_path: str) -> str:
    """Return the first known engine name in the path, else "unknown".

    DbC:
        precondition: ``rel_path`` is a normalized (forward-slash) receipt path.
        postcondition: the result is one of ``_ENGINE_CANDIDATES`` or "unknown".
    """
    for eng in _ENGINE_CANDIDATES:
        if eng in rel_path:
            return eng
    return "unknown"


def classify_receipt(
    rel_path: str,
    data: Mapping[str, Any],
) -> tuple[str, str, str | None, str | None]:
    """Pure classification function returning (engine, lane, capture, reason)."""
    p = rel_path.replace("\\", "/")
    engine = "unknown"
    lane = "unclassified"
    capture: str | None = None
    reason: str | None = None

    if "tour_baselines/evidence" in p:
        engine, lane = "tools", "tour_baselines"
        capture = "driver" if "driver" in p else ("iron" if "iron" in p else None)
    elif "simscape_tour_matching" in p:
        engine, lane, capture = "simscape", "native", "driver"
    elif "opensim_tour_matching" in p:
        engine, lane, capture = "opensim", "tour_matching", "driver"
    elif "ground_support" in p:
        lane = "ground_support"
        engine = str(data.get("backend", "mujoco")).lower()
        capture = "driver" if "driver" in p else ("iron" if "iron" in p else None)
    elif "fb4_calibration" in p:
        lane = "fb4_calibration"
        capture = "driver"
        engine = _engine_from_path(p)
    elif "fb6_parity" in p:
        lane = "fb6_parity"
        capture = "driver"
        engine = _engine_from_path(p)
    elif "fb5_matching" in p:
        lane = "fb5_matching"
        capture = "driver"
        engine = _engine_from_path(p)
    elif "replays" in p:
        lane = "replays"
        capture = "driver"
        engine = _engine_from_path(p)
    elif "fb3_" in p:
        lane = "fb3_kinematics"
        capture = "driver"
        engine = _engine_from_path(p)
    elif "setup_parity" in p:
        lane, engine = "setup_parity", "mujoco"
        capture = "driver" if "driver" in p else ("iron" if "iron" in p else None)
    elif "anthropometry" in p:
        lane, engine, capture = "anthropometry", "mujoco", "driver"
    elif "subject_presets" in p:
        lane, engine = "anthropometry", "opensim"
        capture = "driver" if "driver" in p else ("iron" if "iron" in p else None)
    elif "visual_layer" in p:
        lane, engine = "visual_layer", "mujoco"
        capture = "driver" if "driver" in p else ("iron" if "iron" in p else None)
    elif "grip_shaft_roll" in p:
        lane, engine = "grip_authoring", "shared"
        club = data.get("club")
        if isinstance(club, Mapping) and isinstance(club.get("alias"), str):
            capture = club["alias"].strip().lower()
        else:
            capture = "iron7"
    elif "viewer" in p:
        lane, engine, capture = "viewer", "mujoco", "driver"
    elif "evidence/matched" in p or "work_package" in data:
        lane = "matched"
        engine = str(data.get("engine", "unknown")).lower()
        capture = "driver" if "driver" in p else ("iron" if "iron" in p else None)
    else:
        lane = "unclassified"
        reason = "Unrecognized directory path structure"

    if "engine" in data and isinstance(data["engine"], str) and data["engine"].strip():
        engine = data["engine"].strip().lower()
    elif (
        "backend" in data
        and isinstance(data["backend"], str)
        and data["backend"].strip()
    ):
        engine = data["backend"].strip().lower()

    if (
        "capture" in data
        and isinstance(data["capture"], str)
        and data["capture"].strip()
    ):
        capture = data["capture"].strip().lower()

    return engine, lane, capture, reason


def extract_artefacts(
    receipt_path: Path,
    data: Mapping[str, Any],
    repo_root: Path,
) -> ArtefactPaths:
    """Discover and resolve associated npz, gif, and mot artefact paths."""
    rdir = receipt_path.parent
    npz_path: str | None = None
    gif_path: str | None = None
    mot_path: str | None = None

    # 1. Search embedded paths in receipt
    for block_name in ("artifacts", "outputs"):
        block = data.get(block_name)
        if isinstance(block, Mapping):
            for k, val in block.items():
                if isinstance(val, str):
                    if val.endswith(".npz") or "npz" in k:
                        npz_path = (
                            (rdir / val).resolve().relative_to(repo_root).as_posix()
                            if (rdir / val).is_file()
                            else None
                        )
                    elif val.endswith(".gif") or "gif" in k:
                        gif_path = (
                            (rdir / val).resolve().relative_to(repo_root).as_posix()
                            if (rdir / val).is_file()
                            else None
                        )
                    elif val.endswith(".mot") or "mot" in k:
                        mot_path = (
                            (rdir / val).resolve().relative_to(repo_root).as_posix()
                            if (rdir / val).is_file()
                            else None
                        )

    # 2. Filesystem search adjacent to receipt if not found
    if npz_path is None:
        npzs = sorted(rdir.glob("*.npz"))
        if npzs:
            npz_path = npzs[0].relative_to(repo_root).as_posix()
    if gif_path is None:
        gifs = sorted(rdir.glob("*.gif"))
        if gifs:
            gif_path = gifs[0].relative_to(repo_root).as_posix()
    if mot_path is None:
        mots = sorted(rdir.glob("*.mot"))
        if mots:
            mot_path = mots[0].relative_to(repo_root).as_posix()

    return ArtefactPaths(npz=npz_path, gif=gif_path, mot=mot_path)


def _load_verdicts_map(repo_root: Path) -> dict[str, Any]:
    """Load pre-evaluated acceptance verdicts from MS-01 if present."""
    path = (
        repo_root
        / "docs"
        / "development"
        / "full_body_models"
        / "evidence"
        / "acceptance"
        / "verdicts_2026-09.json"
    )
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def extract_acceptance(
    rel_path: str,
    data: Mapping[str, Any],
    verdicts_map: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve the acceptance block from the MS-01 verdict registry or the receipt.

    Fail-closed (MS-100): only a verdict produced by ``acceptance.evaluate``
    (recognisable by its non-empty ``gates`` list) can mark a row accepted.
    An explicit scientific disqualification is preserved as ``REJECTED``;
    a receipt's self-declared ``accepted`` flag, or an ``acceptance`` block
    without gate results, is reported as ``UNVERIFIED`` and never as PASSED.
    """
    if verdicts_map and rel_path in verdicts_map:
        return dict(verdicts_map[rel_path])
    statuses = data.get("statuses")
    if (
        isinstance(statuses, Mapping)
        and statuses.get("scientific_qualification") == "disqualified"
    ):
        return {
            "horizon": "G1",
            "is_physically_accepted": False,
            "status": "REJECTED",
            "qualification_note": (
                "receipt declares scientific_qualification=disqualified; "
                "the ledger preserves it as rejected evidence"
            ),
        }
    if "acceptance" in data and isinstance(data["acceptance"], Mapping):
        block = dict(data["acceptance"])
        if block.get("gates"):
            return block
        return _unverified(
            block.get("horizon", "G1"), "acceptance block carries no gate results"
        )
    if "receipt" in data and isinstance(data["receipt"], Mapping):
        inner = data["receipt"]
        if "accepted" in inner:
            return _unverified(
                "G1",
                f"self-reported accepted={bool(inner.get('accepted'))}; "
                "not evaluated by acceptance.py",
            )
    if data.get("schema_version") == "segment-fit-receipt/1" and isinstance(
        data.get("verdict"), str
    ):
        return _unverified(
            "G1",
            f"segment-fit-receipt/1 verdict={data['verdict']}; "
            "diagnostic segment-fit audit, not an MS-01 execution receipt",
        )
    return None


def _unverified(horizon: Any, note: str) -> dict[str, Any]:
    return {
        "horizon": str(horizon),
        "is_physically_accepted": False,
        "status": "UNVERIFIED",
        "qualification_note": note,
    }


@precondition(
    lambda roots=None, repo_root=None: (
        roots is None or isinstance(roots, (list, tuple))
    ),
    "roots must be None or Sequence[Path]",
)
@postcondition(
    lambda result: all(
        not Path(r.receipt_path).is_absolute() and len(r.sha256) == 64
        for r in result.rows
    ),
    "every row has receipt_path relative to repo root and sha256 of the receipt file",
)
def scan(
    roots: Sequence[Path] | None = None,
    repo_root: Path | None = None,
) -> Ledger:
    """Discover, classify, and index every committed execution receipt into a Ledger."""
    root = repo_root or _find_repo_root()
    search_roots = roots if roots is not None else [root / r for r in DEFAULT_ROOTS]

    verdicts = _load_verdicts_map(root)
    discovered_files: set[Path] = set()
    for s_root in search_roots:
        resolved_s = Path(s_root).resolve()
        if resolved_s.is_dir():
            for f in resolved_s.rglob("*.json"):
                if f.is_file() and "receipt" in f.name.lower():
                    discovered_files.add(f.resolve())

    rows: list[LedgerRow] = []
    for f in sorted(discovered_files):
        rel_str: str
        try:
            rel_str = f.relative_to(root).as_posix()
        except ValueError:
            matched_rel: str | None = None
            for s_root in search_roots:
                try:
                    matched_rel = f.relative_to(Path(s_root).resolve()).as_posix()
                    break
                except ValueError:
                    continue
            rel_str = matched_rel if matched_rel is not None else f.name

        sha = _compute_sha256(f)
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(data, Mapping):
                data = {}
        except Exception as exc:
            rows.append(
                LedgerRow(
                    receipt_path=rel_str,
                    sha256=sha,
                    engine="unknown",
                    lane="unclassified",
                    capture=None,
                    candidate_sha=None,
                    horizon_s=None,
                    metrics=SharedMetrics(),
                    acceptance=None,
                    artefacts=ArtefactPaths(),
                    reason=f"Failed to parse receipt JSON: {exc}",
                )
            )
            continue

        if data.get("schema_version") in NON_SWING_RECEIPT_SCHEMAS:
            continue

        engine, lane, capture, reason = classify_receipt(rel_str, data)
        metrics = extract_metrics(data)
        cand_sha = extract_candidate_sha(data)
        horizon = extract_horizon_s(data)
        artefacts = extract_artefacts(f, data, root)
        acceptance = extract_acceptance(rel_str, data, verdicts)

        rows.append(
            LedgerRow(
                receipt_path=rel_str,
                sha256=sha,
                engine=engine,
                lane=lane,
                capture=capture,
                candidate_sha=cand_sha,
                horizon_s=horizon,
                metrics=metrics,
                acceptance=acceptance,
                artefacts=artefacts,
                reason=reason,
            )
        )

    # Deterministic sorting by receipt_path
    rows.sort(key=lambda r: r.receipt_path)

    return Ledger(
        schema_version="1.0.0",
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        total_receipts=len(rows),
        rows=rows,
    )


def derive_candidate_verdict(rel_path: str, data: Mapping[str, Any]) -> dict[str, Any]:
    """Derive QUALIFIED/REJECTED verdict from candidate gates and metric recomputation."""
    from .evidence_validator import (
        _CORE_CANDIDATE_GATES,
        _PELVIS_YAW_GATES,
        validate_candidate_gate_metrics,
    )

    gates = data.get("gates")
    metric_issues = validate_candidate_gate_metrics(rel_path, data)
    reasons: list[str] = [issue.message for issue in metric_issues]
    failed_gates: list[str] = []
    missing_core: list[str] = []
    has_pelvis_yaw = False
    if isinstance(gates, Mapping) and gates:
        failed_gates = sorted(
            name for name, passed in gates.items() if passed is not True
        )
        if failed_gates:
            reasons.append(f"failed gates: {', '.join(failed_gates)}")
        missing_core = [gate for gate in _CORE_CANDIDATE_GATES if gate not in gates]
        if missing_core:
            reasons.append(f"missing required core gates: {', '.join(missing_core)}")
        has_pelvis_yaw = any(gate in gates for gate in _PELVIS_YAW_GATES)
        if not has_pelvis_yaw:
            reasons.append("missing required pelvis_yaw gate")
    else:
        reasons.append("missing or empty gates block")

    qualified = (
        isinstance(gates, Mapping)
        and bool(gates)
        and not failed_gates
        and not missing_core
        and has_pelvis_yaw
        and not metric_issues
    )
    return {
        "candidate_path": rel_path,
        "candidate_id": data.get("candidate_id"),
        "declared_accepted": data.get("accepted"),
        "is_physically_accepted": qualified,
        "verdict": "QUALIFIED" if qualified else "REJECTED",
        "gates_passed": data.get("gates_passed"),
        "reasons": reasons,
    }


def scan_candidate_packages(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Discover and derive qualification verdicts for ``candidates/*.json`` packages."""
    root = repo_root or _find_repo_root()
    candidates_dir = root / "candidates"
    if not candidates_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for pkg in sorted(candidates_dir.glob("*.json")):
        rel_str = pkg.relative_to(root).as_posix()
        data = json.loads(pkg.read_text(encoding="utf-8"))
        if isinstance(data, Mapping):
            entries.append(derive_candidate_verdict(rel_str, data))
    return entries
