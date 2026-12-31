"""Matched-swing ledger API service (MS-85, #10358).

Read-only access to the matched-swing run ledger, receipts, candidate packages,
parity reports, and animation artefacts. Reuses the MS-02 ledger scanner and
MS-80 browser resolution rules without exposing absolute filesystem paths in
public responses (run ids are receipt SHA-256 digests from the ledger).
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.shared.python.contracts import postcondition, precondition
from src.shared.python.motion_matching.ledger import (
    default_ledger_path,
    find_repo_root,
)
from src.shared.python.motion_matching.ledger_schema import Ledger, LedgerRow
from src.tools.matched_swing_browser.gif_frames import (
    GifReplay,
    gif_frame_info,
)
from src.tools.matched_swing_browser.model import (
    MatchedSwingBrowserModel,
    MatchedSwingFilter,
)

__all__ = [
    "MatchedSwingJobError",
    "MatchedSwingsService",
    "PhysicalGate",
    "RunCapabilities",
    "RunSummary",
]


@dataclass(frozen=True)
class MatchedSwingJobError:
    """Typed error surfaced to API clients when an artefact is unavailable."""

    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """Serialize the public error code and explanation."""
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class RunCapabilities:
    """Explicit model/horizon capabilities advertised for a ledger row."""

    has_candidate_npz: bool
    has_video_export: bool
    has_animation_gif: bool
    has_parity_report: bool
    candidate_profile: str | None
    horizon_s: float | None

    def to_dict(self) -> dict[str, Any]:
        """Describe the available replay artifacts and model settings."""
        return {
            "has_candidate_npz": self.has_candidate_npz,
            "has_video_export": self.has_video_export,
            "has_animation_gif": self.has_animation_gif,
            "has_parity_report": self.has_parity_report,
            "candidate_profile": self.candidate_profile,
            "horizon_s": self.horizon_s,
        }


def _optional_float(value: object) -> float | None:
    """Return ``value`` as a finite float, or None (unavailable, never zero)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _marker_labels(manifest: object) -> list[str]:
    """Return the manifest's marker names, or none unless every one is usable text."""
    labels = manifest.get("marker_names") if isinstance(manifest, dict) else None
    if not isinstance(labels, list):
        return []
    usable = all(isinstance(label, str) and label.strip() for label in labels)
    return labels if usable else []


def _json_coordinates(values: np.ndarray[Any, Any]) -> list[float | None]:
    """Return coordinates for strict JSON, with ``None`` for a lost component."""
    return [_optional_float(float(v)) for v in values]


@dataclass(frozen=True)
class PhysicalGate:
    """A single physical acceptance gate evaluated for a run (desktop parity,
    see ``MatchedSwingBrowserWidget._populate_gates_info``)."""

    name: str
    status: str
    measured: float | None
    threshold: float | None
    unit: str

    def to_dict(self) -> dict[str, Any]:
        """Expose the gate outcome, measurement, threshold and units."""
        return {
            "name": self.name,
            "status": self.status,
            "measured": self.measured,
            "threshold": self.threshold,
            "unit": self.unit,
        }


@dataclass(frozen=True)
class RunSummary:
    """Public ledger row summary — no absolute paths."""

    id: str
    engine: str
    lane: str
    capture: str | None
    candidate_sha256: str | None
    receipt_sha256: str
    horizon_s: float | None
    verdict: str
    metrics: dict[str, float | None]
    capabilities: RunCapabilities
    reason: str | None = None
    qualification_note: str | None = None
    gates: list[PhysicalGate] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize a ledger row without local artifact paths."""
        return {
            "id": self.id,
            "engine": self.engine,
            "lane": self.lane,
            "capture": self.capture,
            "candidate_sha256": self.candidate_sha256,
            "receipt_sha256": self.receipt_sha256,
            "horizon_s": self.horizon_s,
            "verdict": self.verdict,
            "metrics": self.metrics,
            "capabilities": self.capabilities.to_dict(),
            "reason": self.reason,
            "qualification_note": self.qualification_note,
            "gates": [gate.to_dict() for gate in self.gates],
        }


class MatchedSwingsService:
    """Resolve matched-swing ledger rows and artefacts for HTTP handlers."""

    def __init__(
        self,
        repo_root: Path | str | None = None,
        ledger_path: Path | str | None = None,
    ) -> None:
        self._repo_root = Path(repo_root or find_repo_root()).resolve()
        self._ledger_path = (
            Path(ledger_path) if ledger_path else default_ledger_path(self._repo_root)
        )
        if not self._ledger_path.is_absolute():
            self._ledger_path = (self._repo_root / self._ledger_path).resolve()
        self._browser = MatchedSwingBrowserModel(self._repo_root)
        self._gif_replay = GifReplay()

    @property
    def repo_root(self) -> Path:
        """Return the root used to resolve ledger-relative artifact paths."""
        return self._repo_root

    @precondition(
        lambda self, capture=None, drive_mode=None, profile=None, ranked=False: (
            (capture is None or isinstance(capture, str))
            and (drive_mode is None or isinstance(drive_mode, str))
            and (profile is None or isinstance(profile, str))
            and isinstance(ranked, bool)
        )
    )
    @postcondition(lambda result: isinstance(result, list))
    def list_runs(
        self,
        *,
        capture: str | None = None,
        drive_mode: str | None = None,
        profile: str | None = None,
        ranked: bool = False,
    ) -> list[RunSummary]:
        """Return ledger rows as public summaries, optionally filtered and ranked by ascending RMSE.

        ``profile`` reuses :meth:`MatchedSwingBrowserModel.filter_rows`'s
        dynamic/kinematic rule (desktop parity, DRY) and is applied before
        ranking, matching the desktop's filter-then-rank order
        (``MatchedSwingBrowserWidget._apply_filters``).
        """
        rows = self._load_rows()
        if profile:
            rows = self._browser.filter_rows(rows, MatchedSwingFilter(profile=profile))
        if ranked:
            ranked_rows = self._browser.rank_candidates(
                rows, capture=capture, drive_mode=drive_mode
            )
            return [self._to_summary(row) for row in ranked_rows]
        if capture or drive_mode:
            crit = MatchedSwingFilter(
                capture=capture or "", drive_mode=drive_mode or ""
            )
            filtered = self._browser.filter_rows(rows, crit)
            return [self._to_summary(row) for row in filtered]
        return [self._to_summary(row) for row in rows]

    @precondition(lambda self, run_id: isinstance(run_id, str) and bool(run_id.strip()))
    def get_row(self, run_id: str) -> LedgerRow:
        """Look up a ledger row by receipt SHA-256 id."""
        normalized = run_id.strip().lower()
        for row in self._load_rows():
            if row.sha256.lower() == normalized:
                return row
        raise KeyError(f"Unknown matched-swing run id: {run_id}")

    @precondition(lambda self, run_id: isinstance(run_id, str) and bool(run_id.strip()))
    def get_run_summary(self, run_id: str) -> RunSummary:
        """Return the public summary for a single run."""
        return self._to_summary(self.get_row(run_id))

    @precondition(lambda self, run_id: isinstance(run_id, str) and bool(run_id.strip()))
    def get_receipt(self, run_id: str) -> dict[str, Any]:
        """Load the receipt JSON for a run."""
        row = self.get_row(run_id)
        receipt_path = self._browser.resolve_artifact_path(row, "receipt")
        if receipt_path is None or not receipt_path.is_file():
            raise FileNotFoundError("Receipt file missing on disk")
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Receipt JSON must be an object")
        return data

    @precondition(lambda self, run_id: isinstance(run_id, str) and bool(run_id.strip()))
    @postcondition(
        lambda result: (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[0], str)
            and isinstance(result[1], str)
        )
    )
    def export_report_markdown(self, run_id: str) -> tuple[str, str]:
        """Render the Markdown fit-quality report for a run.

        Delegates to :meth:`export_report_file` (``fmt="md"``) so Markdown and
        PDF reports can never diverge on report formatting (DRY).

        Returns:
            Tuple of ``(markdown_text, suggested_filename)``.

        Raises:
            KeyError: ``run_id`` is not in the ledger.
            FileNotFoundError: the run has no receipt file on disk.
        """
        content, filename, _media_type = self.export_report_file(run_id, "md")
        return content.decode("utf-8"), filename

    @precondition(
        lambda self, run_id, fmt: (
            isinstance(run_id, str) and bool(run_id.strip()) and fmt in {"md", "pdf"}
        )
    )
    @postcondition(
        lambda result: (
            isinstance(result, tuple)
            and len(result) == 3
            and isinstance(result[0], bytes)
            and isinstance(result[1], str)
            and isinstance(result[2], str)
        )
    )
    def export_report_file(
        self, run_id: str, fmt: Literal["md", "pdf"]
    ) -> tuple[bytes, str, str]:
        """Render the fit-quality report for a run as Markdown or PDF bytes.

        Reuses :func:`export_report` exactly as the desktop exporter does
        (``MatchedSwingBrowserWidget._on_export_report`` in gui.py), writing
        into a temporary directory and reading the bytes back so the desktop
        and web surfaces can never diverge on report formatting (DRY).

        Returns:
            Tuple of ``(content_bytes, suggested_filename, media_type)``.

        Raises:
            KeyError: ``run_id`` is not in the ledger.
            FileNotFoundError: the run has no receipt file on disk.
        """
        from src.shared.python.motion_matching.export import export_report

        row = self.get_row(run_id)
        receipt_path = self._browser.resolve_artifact_path(row, "receipt")
        if receipt_path is None or not receipt_path.is_file():
            raise FileNotFoundError("No receipt file found for this run.")
        npz_path = self._browser.resolve_artifact_path(row, "npz")

        filename = f"fit_report_{row.engine}_{row.capture or 'swing'}.{fmt}"
        media_type = (
            "application/pdf" if fmt == "pdf" else "text/markdown; charset=utf-8"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / filename
            export_report(receipt_path, out_path, candidate=npz_path)
            content = out_path.read_bytes()
        return content, filename, media_type

    @precondition(
        lambda self, run_id, fmt: (
            isinstance(run_id, str) and bool(run_id.strip()) and fmt in {"gif", "mp4"}
        )
    )
    @postcondition(
        lambda result: (
            isinstance(result, tuple)
            and len(result) == 3
            and isinstance(result[0], bytes)
            and isinstance(result[1], str)
            and isinstance(result[2], str)
        )
    )
    def export_video_file(
        self, run_id: str, fmt: Literal["gif", "mp4"]
    ) -> tuple[bytes, str, str]:
        """Render the candidate marker-overlay animation for a run as GIF/MP4 bytes.

        Reuses :func:`export_video` exactly as the desktop exporter does
        (``MatchedSwingBrowserWidget._on_export_video`` in gui.py) with the
        same defaults, so the desktop and web surfaces can never diverge on
        video rendering (DRY).

        Returns:
            Tuple of ``(content_bytes, suggested_filename, media_type)``.

        Raises:
            KeyError: ``run_id`` is not in the ledger.
            FileNotFoundError: the run has no candidate NPZ package on disk.
            ValueError: the candidate lacks the marker trajectories required
                for video export.
        """
        from src.shared.python.motion_matching.export import export_video

        row = self.get_row(run_id)
        npz_path = self._browser.resolve_artifact_path(row, "npz")
        if npz_path is None or not npz_path.is_file():
            raise FileNotFoundError("No candidate package found for this run.")

        filename = f"{row.engine}_{row.capture or 'swing'}.{fmt}"
        media_type = "video/mp4" if fmt == "mp4" else "image/gif"
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / filename
            export_video(npz_path, row.engine, out_path)
            content = out_path.read_bytes()
        return content, filename, media_type

    @precondition(
        lambda self, run_id, artifact: (
            isinstance(run_id, str)
            and bool(run_id.strip())
            and artifact in {"candidate", "gif", "parity"}
        )
    )
    def resolve_artifact_path(
        self,
        run_id: str,
        artifact: Literal["candidate", "gif", "parity"],
    ) -> Path:
        """Resolve an on-disk artefact path for streaming handlers."""
        row = self.get_row(run_id)
        if artifact == "candidate":
            path = self._browser.resolve_artifact_path(row, "npz")
        elif artifact == "gif":
            path = self._browser.resolve_artifact_path(row, "gif")
        else:
            path = self._browser.resolve_artifact_path(row, "parity")
        if path is None or not path.is_file():
            raise FileNotFoundError(f"{artifact} artefact missing for run {run_id}")
        return path

    @precondition(lambda self, run_id: isinstance(run_id, str) and bool(run_id.strip()))
    @postcondition(lambda result: isinstance(result, dict) and "distances_m" in result)
    def marker_error_map(self, run_id: str) -> dict[str, Any]:
        """Load observed distances only for a candidate resolved by this ledger."""
        from src.tools.matched_swing_browser.error_map import marker_error_map

        path = self.resolve_artifact_path(run_id, "candidate")
        return {
            "schema_version": "marker-error-map/1",
            "id": run_id,
            **marker_error_map(path),
        }

    @precondition(lambda self, run_id: isinstance(run_id, str) and bool(run_id.strip()))
    @postcondition(lambda result: isinstance(result, dict))
    def animation_frame_info(self, run_id: str) -> dict[str, Any]:
        """Return frame count, per-frame durations, and size for a run's GIF.

        Delegates to :func:`gif_frames.gif_frame_info` on the GIF path
        resolved via :meth:`resolve_artifact_path` (never exposing the
        absolute path itself to callers).

        Raises:
            KeyError: ``run_id`` is not in the ledger.
            FileNotFoundError: the run has no GIF artefact on disk.
            ValueError: the artefact is not a readable GIF image.
        """
        gif_path = self.resolve_artifact_path(run_id, "gif")
        return gif_frame_info(gif_path)

    @precondition(lambda self, run_id, index: isinstance(run_id, str) and index >= 0)
    @postcondition(lambda result: isinstance(result, bytes))
    def animation_frame_png(self, run_id: str, index: int) -> bytes:
        """Return one decoded GIF frame as PNG bytes.

        Raises:
            KeyError: ``run_id`` is not in the ledger.
            FileNotFoundError: the run has no GIF artefact on disk.
            ValueError: the artefact is not a readable GIF image.
            IndexError: ``index`` is out of range for the GIF.
        """
        gif_path = self.resolve_artifact_path(run_id, "gif")
        return self._gif_replay.frame_png(gif_path, index)

    @precondition(
        lambda self, run_id, frame_index: isinstance(run_id, str) and frame_index >= 0
    )
    @postcondition(lambda result: isinstance(result, list))
    def candidate_preview_joints(
        self, run_id: str, frame_index: int = 0
    ) -> list[dict[str, Any]]:
        """Build MocapSkeleton3D-compatible joints from candidate marker positions."""
        from src.shared.python.motion_matching.candidate_io import load_candidate

        npz_path = self.resolve_artifact_path(run_id, "candidate")
        candidate = load_candidate(npz_path, validate_checksums=False)
        markers = candidate.markers.model_markers_m
        if markers is None:
            raise ValueError("Candidate package has no model_markers_m")
        if frame_index >= markers.shape[0]:
            raise IndexError(f"Frame index {frame_index} out of range")
        names = candidate.metadata.marker_names or tuple(
            f"marker_{idx}" for idx in range(markers.shape[1])
        )
        joints: list[dict[str, Any]] = []
        for idx, name in enumerate(names):
            pos = markers[frame_index, idx]
            joints.append(
                {
                    "name": name,
                    "position": [float(pos[0]), float(pos[1]), float(pos[2])],
                    "confidence": 1.0,
                    "parent": None,
                }
            )
        return joints

    @precondition(lambda self, run_id: isinstance(run_id, str) and bool(run_id.strip()))
    def candidate_frame_count(self, run_id: str) -> int:
        """Return the number of preview frames available in the candidate package."""
        npz_path = self.resolve_artifact_path(run_id, "candidate")
        with np.load(npz_path, allow_pickle=False) as data:
            markers = data.get("model_markers_m")
            if markers is None:
                raise ValueError("Candidate package has no model_markers_m")
            return int(markers.shape[0])

    @precondition(
        lambda self, run_id, frame_index=0: isinstance(run_id, str) and frame_index >= 0
    )
    @postcondition(lambda result: isinstance(result, dict))
    def candidate_preview_frame(
        self, run_id: str, frame_index: int = 0
    ) -> dict[str, Any]:
        """Return model joints, observed markers and residuals for one frame.

        Non-finite coordinates serialize as null and exclude the pair from
        the RMS. With no valid pairs, the RMS also serializes as null.
        """
        row = self.get_row(run_id)
        npz_path = self.resolve_artifact_path(run_id, "candidate")
        with np.load(npz_path, allow_pickle=False) as data:
            model_markers = data.get("model_markers_m")
            if model_markers is None:
                raise ValueError("Candidate package has no model_markers_m")
            if frame_index >= model_markers.shape[0]:
                raise IndexError(f"Frame index {frame_index} out of range")

            target_markers = data.get("target_markers_m")
            valid_mask = data.get("marker_validity")

            # Parse marker names from manifest if available
            names: tuple[str, ...] = ()
            if "manifest_json" in data:
                try:
                    manifest = json.loads(str(data["manifest_json"]))
                    raw_names = _marker_labels(manifest)
                    if raw_names:
                        names = tuple(raw_names)
                except (
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError,
                    UnicodeDecodeError,
                ):
                    names = ()  # Use generated marker labels for malformed metadata.
            if not names:
                names = tuple(f"marker_{idx}" for idx in range(model_markers.shape[1]))

            n_markers = model_markers.shape[1]
            joints: list[dict[str, Any]] = []
            targets: list[dict[str, Any]] = []
            residuals: list[dict[str, Any]] = []

            vm_frame = (
                valid_mask[frame_index]
                if valid_mask is not None and frame_index < len(valid_mask)
                else np.ones(n_markers, dtype=bool)
            )

            diff_sq_list: list[float] = []

            for idx in range(n_markers):
                name = names[idx] if idx < len(names) else f"marker_{idx}"
                m_pos = model_markers[frame_index, idx]
                joints.append(
                    {
                        "name": name,
                        "position": _json_coordinates(m_pos),
                        "confidence": 1.0,
                        "parent": None,
                    }
                )

                if target_markers is not None and frame_index < len(target_markers):
                    t_pos = target_markers[frame_index, idx]
                    diff = m_pos - t_pos
                    mag = float(np.linalg.norm(diff))
                    is_valid = bool(vm_frame[idx]) and math.isfinite(mag)
                    targets.append(
                        {
                            "name": name,
                            "position": _json_coordinates(t_pos),
                            "valid": is_valid,
                        }
                    )
                    residuals.append(
                        {
                            "name": name,
                            "vector": _json_coordinates(diff),
                            "magnitude_m": _optional_float(mag),
                            "valid": is_valid,
                        }
                    )
                    if is_valid:
                        diff_sq_list.append(float(np.sum(diff**2)))

            rms_error = float(np.sqrt(np.mean(diff_sq_list))) if diff_sq_list else None

            return {
                "id": run_id,
                "frame_index": frame_index,
                "frame_count": int(model_markers.shape[0]),
                "joints": joints,
                "target_markers": targets,
                "residual_vectors": residuals,
                "rms_error_m": rms_error,
                "verdict": MatchedSwingBrowserModel.extract_verdict_string(row),
                "drive_mode": MatchedSwingBrowserModel.extract_drive_mode(row),
            }

    @precondition(lambda self, run_id: isinstance(run_id, str) and bool(run_id.strip()))
    @postcondition(lambda result: isinstance(result, dict))
    def candidate_preview_residual_summary(self, run_id: str) -> dict[str, Any]:
        """Compute residual summary across all frames for web/API consumers."""
        from src.tools.tour_matching_viewer.core import (
            ReplayData,
            compute_residual_summary,
        )

        row = self.get_row(run_id)
        npz_path = self.resolve_artifact_path(run_id, "candidate")
        with np.load(npz_path, allow_pickle=False) as data:
            times = data["time_s"]
            q = data.get("q", np.zeros((len(times), 0)))
            mm = data.get("model_markers_m")
            tm = data.get("target_markers_m")
            vm = data.get("marker_validity")
            drive_mode = MatchedSwingBrowserModel.extract_drive_mode(row)

            replay = ReplayData(
                time_s=times,
                coordinates=q,
                model_markers_m=mm,
                target_markers_m=tm,
                valid_mask=vm,
                drive_mode=drive_mode,
            )
            summary = compute_residual_summary(replay)
            return {
                "id": run_id,
                "worst_frame_idx": summary.worst_frame_idx,
                "worst_time_s": summary.worst_time_s,
                "worst_phase": summary.worst_phase,
                "worst_marker_name": summary.worst_marker_name,
                "worst_marker_idx": summary.worst_marker_idx,
                "max_marker_error_m": summary.max_marker_error_m,
                "mean_rms_m": summary.mean_rms_m,
                "worst_frame_rms_m": summary.worst_frame_rms_m,
                "verdict": MatchedSwingBrowserModel.extract_verdict_string(row),
                "drive_mode": drive_mode,
            }

    def _load_rows(self) -> list[LedgerRow]:
        rows = self._browser.load_ledger(self._ledger_path)
        return rows

    @staticmethod
    def _npz_supports_video_export(npz_path: Path | None) -> bool:
        """Return True when the candidate package can render marker-overlay video."""
        if npz_path is None or not npz_path.is_file():
            return False
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                times = data.get("time_s")
                model_markers = data.get("model_markers_m")
                target_markers = data.get("target_markers_m")
        except (OSError, ValueError):
            return False
        if times is None or len(times) < 2:
            return False
        return model_markers is not None and target_markers is not None

    def _to_summary(self, row: LedgerRow) -> RunSummary:
        verdict = MatchedSwingBrowserModel.extract_verdict_string(row)
        npz_path = self._browser.resolve_artifact_path(row, "npz")
        caps = RunCapabilities(
            has_candidate_npz=bool(row.artefacts.npz),
            has_video_export=self._npz_supports_video_export(npz_path),
            has_animation_gif=bool(row.artefacts.gif),
            has_parity_report=self._browser.resolve_artifact_path(row, "parity")
            is not None,
            candidate_profile=self._candidate_profile(row),
            horizon_s=row.horizon_s,
        )
        metrics = {
            "whole_marker_rmse_m": row.metrics.whole_marker_rmse_m,
            "early_marker_rmse_m": row.metrics.early_marker_rmse_m,
            "terminal_marker_rmse_m": row.metrics.terminal_marker_rmse_m,
            "club_marker_rmse_m": row.metrics.club_marker_rmse_m,
            "pelvis_yaw_rmse_rad": row.metrics.pelvis_yaw_rmse_rad,
        }
        return RunSummary(
            id=row.sha256,
            engine=row.engine,
            lane=row.lane,
            capture=row.capture,
            candidate_sha256=row.candidate_sha,
            receipt_sha256=row.sha256,
            horizon_s=row.horizon_s,
            verdict=verdict,
            metrics=metrics,
            capabilities=caps,
            reason=row.reason,
            qualification_note=self._qualification_note(row),
            gates=self._extract_gates(row),
        )

    @staticmethod
    def _qualification_note(row: LedgerRow) -> str | None:
        """Extract the acceptance qualification note.

        Mirrors ``MatchedSwingBrowserWidget._populate_gates_info`` in
        gui.py, which reads ``row.acceptance.get("qualification_note")`` for
        the desktop rejection/qualification text only when the acceptance
        block records gates (otherwise it shows ``reason``). Unlike the
        desktop widget, this does not fall back to ``reason`` — ``reason``
        stays a separate field and callers display ``note ?? reason``.
        """
        if not row.acceptance or "gates" not in row.acceptance:
            return None
        note = row.acceptance.get("qualification_note")
        return note if isinstance(note, str) and note.strip() else None

    @staticmethod
    def _candidate_profile(row: LedgerRow) -> str | None:
        acceptance = row.acceptance or {}
        profile = acceptance.get("candidate_profile")
        if isinstance(profile, str) and profile.strip():
            return profile.strip()
        return None

    @staticmethod
    def _extract_gates(row: LedgerRow) -> list[PhysicalGate]:
        """Build the public gate list from the ledger acceptance block.

        Mirrors ``MatchedSwingBrowserWidget._populate_gates_info`` so the web
        and desktop clients render the same physical-gate evidence.
        """
        if not row.acceptance or "gates" not in row.acceptance:
            return []
        gates: list[PhysicalGate] = []
        for gate in row.acceptance.get("gates") or []:
            if not isinstance(gate, dict):
                continue
            gates.append(
                PhysicalGate(
                    name=str(gate.get("name", "gate")),
                    status=str(gate.get("status", "")).upper(),
                    measured=_optional_float(gate.get("measured")),
                    threshold=_optional_float(gate.get("threshold")),
                    unit=str(gate.get("unit", "m")),
                )
            )
        return gates

    @classmethod
    def from_ledger_file(
        cls, ledger_path: Path, repo_root: Path
    ) -> MatchedSwingsService:
        """Construct a service bound to an explicit ledger file (tests)."""
        return cls(repo_root=repo_root, ledger_path=ledger_path)
