"""OpenSim document Inverse Kinematics runner and receipt generator (MS-41 #10340).

Executes OpenSim InverseKinematicsTool on the exported full-body anthropometric
document model using the 34-marker validity policy (MS-04), evaluates marker kinematics,
exports candidate NPZ and IK motion, and produces a validated ground-support receipt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.engines.physics_engines.opensim.python.osim46_units import (
    table_in_degrees,
)
from src.engines.physics_engines.opensim.python.tour_matching.marker_map import (
    ANTHRO_DOCUMENT_MARKER_BODIES,
    build_ik_task_set,
    marker_weights,
)
from src.engines.physics_engines.opensim.python.tour_matching.trc import (
    read_trc,
    write_trc,
)
from src.shared.python.contracts import postcondition, precondition
from src.shared.python.motion_matching.tour_capture_contract import TourCapture
from src.shared.python.motion_matching.candidate import (
    CANDIDATE_SCHEMA_VERSION,
    CandidateMarkers,
    CandidateMetadata,
    CandidateProfile,
    MatchedSwingCandidate,
)
from src.shared.python.motion_matching.candidate_io import save_candidate
from src.shared.python.motion_matching.pipeline.dynamics import segment_rms
from src.shared.python.engine_core.opensim_runtime import import_opensim

logger = logging.getLogger(__name__)

# IK-only receipt: not a ground-support receipt (no ground/address/dynamics stages).
OPENSIM_IK_RECEIPT_SCHEMA = "opensim-document-ik/v1"

_REPO_ROOT = Path(__file__).resolve().parents[6]

DEFAULT_SPEC_PATH = (
    _REPO_ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
)
DEFAULT_OSIM_PATH = (
    _REPO_ROOT
    / "src/engines/physics_engines/opensim/models/generated/full_body_anthro_driver.osim"
)
DEFAULT_TRC_PATH = (
    _REPO_ROOT
    / "docs/development/opensim_tour_matching/evidence/tour_average_tracked.trc"
)
DEFAULT_OUT_DIR = (
    _REPO_ROOT
    / "docs/development/full_body_models/evidence/ground_support/anthro_driver_opensim"
)
CANONICAL_RECEIPT_PATH = (
    _REPO_ROOT
    / "docs/development/full_body_models/evidence/ground_support/anthro_driver/receipt.json"
)


def _compute_sha256(path: Path) -> str:
    """Compute SHA256 of file contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_ik_overlay_gif(
    observed_m: np.ndarray,
    predicted_m: np.ndarray,
    valid_mask: np.ndarray,
    time_s: np.ndarray,
    out_path: Path,
    stride: int = 6,
) -> None:
    """Generate 3D animated GIF comparing observed mocap vs OpenSim model markers."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
    except ImportError:
        logger.warning("matplotlib not available; skipping GIF generation")
        return

    frames_to_plot = np.arange(0, len(time_s), stride)
    fig = plt.figure(figsize=(7, 7))
    ax: Any = fig.add_subplot(111, projection="3d")

    def update(frame_idx: int) -> list[Any]:
        ax.clear()
        f = int(frames_to_plot[frame_idx])
        v = valid_mask[f]
        obs = observed_m[f, v]
        pred = predicted_m[f, v]

        ax.scatter(
            obs[:, 0],
            obs[:, 1],
            obs[:, 2],
            c="blue",
            label="Observed Mocap",
            s=22,
            alpha=0.75,
        )
        ax.scatter(
            pred[:, 0],
            pred[:, 1],
            pred[:, 2],
            c="red",
            label="OpenSim Model",
            s=22,
            alpha=0.75,
        )

        ax.set_xlim(0.0, 1.6)
        ax.set_ylim(-0.8, 0.8)
        ax.set_zlim(-0.1, 1.8)
        ax.set_xlabel("X (forward) [m]")
        ax.set_ylabel("Y (lateral) [m]")
        ax.set_zlabel("Z (up) [m]")
        ax.set_title(
            f"OpenSim Document IK - Frame {f + 1}/{len(time_s)} (t = {time_s[f]:.3f}s)"
        )
        ax.legend(loc="upper right")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames_to_plot), blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer="pillow", fps=15)
    plt.close(fig)


def _load_mot_table(
    mot_path: Path,
    coord_names: Sequence[str],
    rotational_mask: Sequence[bool],
) -> tuple[np.ndarray, np.ndarray]:
    """Parse TimeSeriesTable or STO/MOT file into time and q array."""
    opensim = import_opensim()

    table = opensim.TimeSeriesTable(str(mot_path))
    in_degrees = table_in_degrees(table)
    col_labels = list(table.getColumnLabels())
    n_rows = table.getNumRows()

    times = np.array([table.getIndependentColumn()[r] for r in range(n_rows)])
    q = np.zeros((n_rows, len(coord_names)))

    for i, name in enumerate(coord_names):
        if name in col_labels:
            col_idx = col_labels.index(name)
            col_vals = np.array(
                [table.getRowAtIndex(r)[col_idx] for r in range(n_rows)]
            )
            if in_degrees and rotational_mask[i]:
                q[:, i] = np.radians(col_vals)
            else:
                q[:, i] = col_vals
    return times, q


def _forward_marker_positions(
    model: Any,
    coord_names: Sequence[str],
    labels: Sequence[str],
    q: np.ndarray,
) -> np.ndarray:
    """Evaluate forward marker positions (N, M, 3) using OpenSim model kinematics."""
    state = model.initSystem()
    coord_set = model.getCoordinateSet()
    marker_set = model.getMarkerSet()

    n_frames = q.shape[0]
    n_markers = len(labels)
    predicted = np.zeros((n_frames, n_markers, 3))

    for f in range(n_frames):
        for i, name in enumerate(coord_names):
            coord_set.get(name).setValue(state, float(q[f, i]), False)
        model.realizePosition(state)
        for m_idx, label in enumerate(labels):
            marker = marker_set.get(label)
            loc = marker.getLocationInGround(state)
            predicted[f, m_idx] = [loc.get(0), loc.get(1), loc.get(2)]
    return predicted


@dataclasses.dataclass(frozen=True)
class IkMeasurement:
    """OpenSim-computed IK results recorded on the receipt (#10960 P1-8).

    Precondition: ``frames >= 0``.
    """

    labels: Sequence[str]
    whole_rmse: float
    seg_rms_dict: Mapping[str, float]
    elapsed_sec: float
    frames: int

    def __post_init__(self) -> None:
        if self.frames < 0:
            raise ValueError(f"frames must be non-negative, got {self.frames}")


def _load_canonical_whole_rmse(canonical_path: Path) -> float:
    """Read the MuJoCo canonical IK RMSE; raise rather than fall back (DbC)."""
    if not canonical_path.is_file():
        raise FileNotFoundError(
            f"Canonical MuJoCo receipt not found at {canonical_path}. "
            "Required for IK parity comparison delta."
        )
    canonical_doc = json.loads(canonical_path.read_text(encoding="utf-8"))
    canonical_ik = canonical_doc.get("ik")
    if not isinstance(canonical_ik, dict) or "marker_rms_m" not in canonical_ik:
        raise ValueError(
            f"Canonical receipt at {canonical_path} missing 'ik.marker_rms_m'"
        )
    return float(canonical_ik["marker_rms_m"])


def _ik_acceptance(whole_rmse: float, canonical_whole_rmse: float) -> dict[str, Any]:
    """IK parity gate plus a not_run dynamics gate; never physically accepted."""
    diff_from_canonical_m = abs(whole_rmse - canonical_whole_rmse)
    ik_within_5mm = diff_from_canonical_m <= 0.005

    gates = [
        {
            "name": "whole_marker_rmse_m",
            "status": "passed" if ik_within_5mm else "failed",
            "threshold": 0.06,
            "measured": float(whole_rmse),
            "unit": "m",
            "reason": (
                f"OpenSim IK whole RMSE {whole_rmse * 1e3:.2f} mm vs MuJoCo canonical "
                f"{canonical_whole_rmse * 1e3:.2f} mm (delta {diff_from_canonical_m * 1e3:.2f} mm "
                f"{'<=' if ik_within_5mm else '>'} 5.00 mm)"
            ),
        },
        {
            "name": "dynamics_stage",
            "status": "not_run",
            "threshold": 0.0,
            "measured": None,
            "unit": "stage",
            "reason": "not_run: use moco",
        },
    ]

    return {
        "horizon": "G1",
        "is_physically_accepted": False,
        "status": "IK_PARITY_ONLY" if ik_within_5mm else "REJECTED",
        "gates": gates,
        "qualification_note": (
            "OpenSim IK on shared document matches MuJoCo canonical within 5 mm"
            if ik_within_5mm
            else "IK marker RMSE exceeds 5 mm threshold against MuJoCo canonical"
        ),
    }


def _build_receipt_dict(
    spec_path: Path,
    candidate_path: Path,
    trc_path: Path,
    measurement: IkMeasurement,
    canonical_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble execution receipt dictionary with only OpenSim-computed fields (DbC).

    Preconditions:
        - spec_path, candidate_path, trc_path are existing files.
        - canonical_receipt_path (or CANONICAL_RECEIPT_PATH) exists and contains valid IK RMSE.

    Postconditions:
        - Receipt excludes inherited MuJoCo stages (dynamics, address, hip_calibration, ground).
        - Frames matches computed frame count.
        - is_physically_accepted is False since dynamics was not run.
    """
    canonical_path = canonical_receipt_path or CANONICAL_RECEIPT_PATH
    canonical_whole_rmse = _load_canonical_whole_rmse(canonical_path)
    whole_rmse = measurement.whole_rmse

    receipt: dict[str, Any] = {
        "schema_version": OPENSIM_IK_RECEIPT_SCHEMA,
        "backend": "opensim",
        "engine": "opensim",
        "base_spec_file": spec_path.name,
        "base_spec_sha256": _compute_sha256(spec_path),
        "spec_file": spec_path.name,
        "spec_sha256": _compute_sha256(spec_path),
        "candidate_sha256": _compute_sha256(candidate_path),
        "capture_sha256": _compute_sha256(trc_path),
        "labels": list(measurement.labels),
        "elapsed_s": float(measurement.elapsed_sec),
        "qualification": (
            "OpenSim full-body IK milestone on shared anthropometric document model "
            "(MS-41 #10340); IK-only, dynamics not_run: use moco"
        ),
        "canonical_reference": {
            "receipt_path": str(canonical_path),
            "whole_marker_rmse_m": canonical_whole_rmse,
        },
        "ik": {
            "frames": int(measurement.frames),
            "marker_rms_m": float(whole_rmse),
            "segment_rms_m": {k: float(v) for k, v in measurement.seg_rms_dict.items()},
        },
        "acceptance": _ik_acceptance(whole_rmse, canonical_whole_rmse),
    }
    return receipt


def _run_opensim_ik_tool(
    model: Any,
    trc_path: Path,
    cap: TourCapture,
    mot_path: Path,
    out_dir: Path,
    max_frames: int | None = None,
) -> None:
    """Configure and execute OpenSim InverseKinematicsTool."""
    opensim = import_opensim()

    end_idx = len(cap.time_s) - 1
    if max_frames is not None and 0 < max_frames < len(cap.time_s):
        end_idx = max_frames - 1

    tool = opensim.InverseKinematicsTool()
    tool.setModel(model)
    tool.setMarkerDataFileName(str(trc_path))
    tool.setStartTime(float(cap.time_s[0]))
    tool.setEndTime(float(cap.time_s[end_idx]))
    tool.setResultsDir(str(out_dir))
    tool.setOutputMotionFileName(str(mot_path))

    tasks = tool.getIKTaskSet()
    weights = marker_weights(is_valid=True)
    for label in cap.labels:
        task = opensim.IKMarkerTask()
        task.setName(label)
        task.setWeight(float(weights.get(label, 1.0)))
        task.setApply(True)
        tasks.cloneAndAppend(task)

    logger.info(
        "Executing OpenSim InverseKinematicsTool across %d frames...", end_idx + 1
    )
    tool.run()


def _build_and_save_candidate(
    out_dir: Path,
    model_path: Path,
    spec_file: Path,
    coord_names: tuple[str, ...],
    cap: TourCapture,
    sol: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Path:
    """Assemble and serialize MatchedSwingCandidate artifact."""
    times, q, pred_markers = sol
    n_calc = len(times)
    meta = CandidateMetadata(
        schema_version=CANDIDATE_SCHEMA_VERSION,
        profile=CandidateProfile.KINEMATIC,
        engine="opensim",
        model_name="full_body_anthro_driver",
        model_sha256=_compute_sha256(model_path),
        document_sha256=_compute_sha256(spec_file),
        coordinate_names=coord_names,
        marker_names=cap.labels,
    )
    markers_payload = CandidateMarkers(
        model_markers_m=pred_markers,
        target_markers_m=cap.points_m[:n_calc],
        marker_validity=cap.valid[:n_calc],
    )
    candidate = MatchedSwingCandidate(
        metadata=meta,
        time_s=times,
        q=q,
        markers=markers_payload,
    )
    candidate_path = out_dir / "candidate.npz"
    save_candidate(candidate, candidate_path)
    return candidate_path


@precondition(
    lambda model_path, trc_path, out_dir, **kwargs: (
        isinstance(model_path, Path)
        and model_path.is_file()
        and isinstance(trc_path, Path)
        and trc_path.is_file()
    ),
    "Paths required",
)
def run_document_ik(
    model_path: Path,
    trc_path: Path,
    out_dir: Path,
    spec_path: Path | None = None,
    stride: int = 1,
    max_frames: int | None = None,
    canonical_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Execute OpenSim InverseKinematicsTool on document model with MS-04 weights."""
    opensim = import_opensim()

    t_start = time.monotonic()
    spec_file = spec_path or DEFAULT_SPEC_PATH
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec_dict = json.loads(spec_file.read_text(encoding="utf-8"))
    coord_names = tuple(spec_dict["coordinate_order"])

    cap = read_trc(trc_path)
    model = opensim.Model(str(model_path))
    model.initSystem()

    coord_set = model.getCoordinateSet()
    rotational_mask = [
        coord_set.get(name).getMotionType() == opensim.Coordinate.Rotational
        for name in coord_names
    ]

    mot_path = out_dir / "ik.mot"
    _run_opensim_ik_tool(model, trc_path, cap, mot_path, out_dir, max_frames)

    times, q = _load_mot_table(mot_path, coord_names, rotational_mask)
    pred_markers = _forward_marker_positions(model, coord_names, cap.labels, q)
    n_calc = len(times)
    obs_m, valid_m = cap.points_m[:n_calc], cap.valid[:n_calc]

    diff = pred_markers - obs_m
    errors = np.sqrt(np.einsum("...i,...i->...", diff, diff))  # Bolt optimization
    whole_rmse = float(np.sqrt(np.mean(errors[valid_m] ** 2)))
    seg_rms_dict = segment_rms(cap.labels, errors, valid_m)

    candidate_path = _build_and_save_candidate(
        out_dir, model_path, spec_file, coord_names, cap, (times, q, pred_markers)
    )

    gif_path = out_dir / "ik_playback.gif"
    generate_ik_overlay_gif(
        obs_m, pred_markers, valid_m, times, gif_path, stride=stride
    )

    receipt_dict = _build_receipt_dict(
        spec_file,
        candidate_path,
        trc_path,
        IkMeasurement(
            labels=cap.labels,
            whole_rmse=whole_rmse,
            seg_rms_dict=seg_rms_dict,
            elapsed_sec=time.monotonic() - t_start,
            frames=n_calc,
        ),
        canonical_receipt_path=canonical_receipt_path,
    )

    receipt_path = out_dir / "receipt.json"
    with open(receipt_path, "w", encoding="utf-8") as f:
        json.dump(receipt_dict, f, indent=2)

    logger.info(
        "OpenSim IK complete: whole RMSE = %.4f m, receipt -> %s",
        whole_rmse,
        receipt_path,
    )
    return {
        "whole_marker_rmse_m": whole_rmse,
        "segment_rms_m": seg_rms_dict,
        "receipt_path": receipt_path,
        "candidate_path": candidate_path,
        "mot_path": mot_path,
        "gif_path": gif_path,
    }
