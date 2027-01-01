"""Orchestration: bundle + receipts to native-viewer clips for several engines."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import logging
from pathlib import Path

import numpy as np

from src.tools.native_viewer_export.render_provenance import BuildRecorder, file_digest
from src.shared.python.biomechanics.grip_plot_model import (
    build_grip_plot_series,
    plot_series_to_json,
)
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export.backends.registry import (
    SHADING_ENGINES,
    make_backend,
)
from src.tools.native_viewer_export.behind_camera import address_anchor, behind_views
from src.tools.native_viewer_export.camera_framing import resolve_lookat
from src.tools.native_viewer_export.core import (
    ENGINES,
    BackendUnavailable,
    ExportResult,
    ExportSettings,
    NativeBackend,
    OverlayFeed,
    SwingInput,
    WriterFactory,
    export_swing,
    load_receipt_rollout,
)
from src.tools.native_viewer_export.overlay import (
    build_overlay_feed,
    detect_impact_time_s,
)
from src.tools.qc_gates.export_wiring import ExporterWiring, verify_export_wiring
from src.tools.native_viewer_export.weight_shift import shift_weight

logger = logging.getLogger(__name__)
GRIP_PLOT_STRIDE = 4  # one grip sample per 4 bundle steps in the plot payload


def write_grip_json(
    swing: SwingInput,
    engine: str,
    feed: OverlayFeed,
    out_dir: Path,
    *,
    impact_time_s: float | None = None,
) -> Path:
    """Write ``<swing>_<engine>_grip_wrench.json`` (the ``/analysis/grip-wrench`` shape)."""
    if feed.grip_analyses is None:
        raise ValueError("overlay feed has no grip analyses")
    steps = swing.bundle.steps
    indices = list(range(0, steps + 1, GRIP_PLOT_STRIDE))
    analyses = feed.grip_analyses(indices)
    times = [k * swing.bundle.dt_s for k in indices]
    events = {"impact": impact_time_s} if impact_time_s is not None else None
    series = build_grip_plot_series(times, analyses, events=events)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{swing.swing}_{engine}_grip_wrench.json"
    path.write_text(plot_series_to_json(series), encoding="utf-8")
    return path


OverlayFactory = Callable[
    [SwingInput, str], tuple[OverlayFeed, tuple[float, float, float]]
]


@dataclass(frozen=True)
class ExportJob:
    """What to render: one swing, per-engine rollouts and an output directory."""

    bundle_path: Path
    out_dir: Path
    swing: str
    club: str
    engines: Sequence[str] = ENGINES
    receipts: Mapping[str, Path] | None = None


def _swing_for(job: ExportJob, bundle: InputBundle, engine: str) -> SwingInput:
    receipt = (job.receipts or {}).get(engine)
    if receipt is None:
        return SwingInput(
            bundle,
            bundle.reference_q,
            job.swing,
            job.club,
            bundle.reference_engine,
            v=bundle.reference_v,
        )
    q, rollout_engine = load_receipt_rollout(receipt, bundle)
    npz = Path(receipt).with_suffix(".npz")
    v = None
    if npz.exists():
        with np.load(npz) as data:
            if "v" in data.files:
                v = np.asarray(data["v"], dtype=float)
    return SwingInput(bundle, q, job.swing, job.club, rollout_engine, v=v)


def run_export(
    job: ExportJob,
    settings: ExportSettings,
    backend_factory: Callable[[str], NativeBackend] = make_backend,
    overlay_factory: OverlayFactory = build_overlay_feed,
    writer_factory: WriterFactory | None = None,
    impact_detector: Callable[[SwingInput], float] = detect_impact_time_s,
    wiring: ExporterWiring | None = None,
) -> list[ExportResult]:
    """Render every requested engine; unavailable backends are skipped, not fatal.

    ``wiring`` resolves the strict exporter gate (#16109): the bundle's own spec
    and ``settings.swing_planes`` are observed here, so a legacy grip or a
    ``norm_share`` hand-load fallback aborts the run before anything renders.
    """
    for engine in job.engines:
        if engine not in ENGINES:
            raise ValueError(
                f"unknown engine {engine!r}; expected one of {list(ENGINES)}"
            )
    bundle_digest = file_digest(job.bundle_path)
    bundle = InputBundle.load(job.bundle_path)
    if file_digest(job.bundle_path) != bundle_digest:
        raise ValueError("bundle changed while loading the render input")
    report = verify_export_wiring(settings, bundle.spec_bytes, wiring)
    results: list[ExportResult] = []
    for engine in job.engines:
        backend = backend_factory(engine)
        reason = backend.unavailable_reason()
        if reason is not None:
            logger.warning("skipping %s: %s", engine, reason)
            results.append(ExportResult(engine, {}, 0, skipped_reason=reason))
            continue
        # the overlay GRF and the render share one weight-shifted swing (#16055)
        swing = shift_weight(_swing_for(job, bundle, engine))
        if settings.shading_enabled and engine not in SHADING_ENGINES:
            logger.warning(
                "segment shading is not supported by %s (supported: %s); "
                "it renders unshaded",
                engine,
                ", ".join(sorted(SHADING_ENGINES)),
            )
        feed, per_settings = None, settings
        if settings.impact_time_s is None and not swing.has_impact_provenance:
            try:
                per_settings = replace(settings, impact_time_s=impact_detector(swing))
            except (BackendUnavailable, ValueError, KeyError, RuntimeError) as exc:
                logger.warning("impact time not detected for %s: %s", engine, exc)
        if settings.overlays:
            try:
                feed, lookat = overlay_factory(swing, engine)
                per_settings = replace(per_settings, lookat_m=lookat)
            except BackendUnavailable as exc:
                logger.warning("rendering %s without overlays: %s", engine, exc)
        per_settings = replace(
            per_settings, lookat_m=resolve_lookat(per_settings.lookat_m, settings)
        )
        if report is not None and engine == "mujoco":
            # a strict run records its per-frame closure telemetry (#16109);
            # the residual is a MuJoCo mjData quantity, so the sidecar belongs
            # to the engine whose worker loop projects it
            per_settings = replace(
                per_settings,
                telemetry_path=Path(job.out_dir)
                / f"{job.swing}_{engine}_telemetry.json",
                strict_wiring_flags=report.to_flags(),
            )
        if not settings.lookat_explicit and behind_views(settings.views):
            per_settings = replace(per_settings, behind_anchor_m=address_anchor(swing))
        result = export_swing(
            backend, swing, per_settings, job.out_dir, feed, writer_factory
        )
        if isinstance(backend, BuildRecorder) and not result.skipped:
            pin = backend.provenance(
                engine, bundle_digest, bundle.spec_sha256, per_settings
            )
            if result.model_card is not None:
                model = result.model_card["golfer_model"]["value"]
                if "trunk_motion" in model:
                    pin["trunk_motion"] = model["trunk_motion"]
            result = replace(result, model_provenance=pin)
        if feed is not None and feed.grip_analyses is not None:
            result = replace(
                result,
                grip_json=write_grip_json(
                    swing,
                    engine,
                    feed,
                    job.out_dir,
                    impact_time_s=per_settings.impact_time_s,
                ),
            )
        results.append(result)
    return results
