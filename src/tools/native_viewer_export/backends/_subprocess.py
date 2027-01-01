"""Run a render worker in a subprocess and read its frames back."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import json
import os
from pathlib import Path
from typing import Any
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np

from src.tools.native_viewer_export.render_provenance import BuildRecorder, ModelBuild
from src.shared.python.force_overlay.glyphs import GlyphSet
from src.tools.native_viewer_export.backends._ball import ball_visibility
from src.tools.native_viewer_export.backends._worker_job import WorkerJob
from src.tools.native_viewer_export.flight_depth import depth_request
from src.tools.native_viewer_export.shading import frames_to_json
from src.tools.native_viewer_export.core import (
    ExportSettings,
    Image8,
    OverlayFeed,
    SwingInput,
    view_lookats,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
WORKER_TIMEOUT_S = 3600


def worker_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Child environment: repo on ``PYTHONPATH``, headless-safe GL settings."""
    env = {**os.environ}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src")])
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.update(extra or {})
    return with_interpreter_libdir(env)


def with_interpreter_libdir(
    env: dict[str, str],
    *,
    platform: str = sys.platform,
    config: Callable[[str], Any] = sysconfig.get_config_var,
    base_prefix: str = sys.base_prefix,
) -> dict[str, str]:
    """Lead ``LD_LIBRARY_PATH`` with this interpreter's ``libpython`` dir (#13896).

    The opensim Linux wheel's ``__init__`` sets ``LD_LIBRARY_PATH = PATH``,
    dropping the ``libpython`` directory a shared-build interpreter (e.g.
    setup-python's tool cache) needs. A worker started after ``import opensim``
    would otherwise link the system ``libpython`` against this interpreter's
    stdlib and fail on ``_ctypes``. The dir is ``<base_prefix>/lib`` because
    relocated builds report ``LIBDIR`` as their build prefix. No-op off Linux,
    for static builds, or when the shared library is not found there.
    """
    soname = config("INSTSONAME")
    if not platform.startswith("linux") or not config("Py_ENABLE_SHARED") or not soname:
        return env
    lib = Path(base_prefix) / "lib"
    if not (lib / str(soname)).is_file():
        return env
    libdir = lib.as_posix()
    current = env.get("LD_LIBRARY_PATH", "")
    if libdir in current.split(":"):
        return env
    return {**env, "LD_LIBRARY_PATH": ":".join(p for p in (libdir, current) if p)}


def stage_job(
    swing: SwingInput,
    settings: ExportSettings,
    indices: Sequence[int],
    overlay: OverlayFeed | None,
    work: Path,
) -> WorkerJob:
    """Write the bundle, rollout and optional glyph sets a worker reads."""
    bundle_path, q_path = work / "bundle.npz", work / "q.npy"
    swing.bundle.save(bundle_path)
    np.save(q_path, swing.q)
    glyphs_path = None
    if overlay is not None:
        glyphs_path = work / "glyphs.json"
        sets: list[GlyphSet] = [overlay.glyphs_at(k) for k in indices]
        glyphs_path.write_text(
            json.dumps([g.to_dict() for g in sets]), encoding="utf-8"
        )
    axial_path, shading = None, None
    if overlay is not None and settings.shading_enabled and settings.shading:
        axial_path = work / "axial.json"
        frames_to_json([overlay.axial_at(k) for k in indices], axial_path)
        shading = settings.shading.to_dict()
    frames = work / "frames"
    frames.mkdir()
    visible = ball_visibility(swing, indices)
    history_path = None
    history: dict[str, Any] | None = None
    if (
        settings.club_history is not None
        or settings.swing_planes is not None
        or settings.mocap_overlay is not None
    ):
        from src.tools.native_viewer_export import club_history

        arrays, history = club_history.history_arrays(
            swing,
            settings.club_history,
            settings.swing_planes,
            settings.mocap_overlay,
            indices,
            impact_time_s=settings.impact_time_s,
        )
        history_npz = work / "history.npz"
        np.savez(history_npz, **arrays)  # type: ignore[arg-type]  # savez stub kwargs
        history_path = str(history_npz)
    ball_flight = list(swing.flight_ball_m) if swing.flight_ball_m else None
    # the telemetry seam opens only for strict runs (settings.telemetry_path is
    # set by the runner after verify_export_wiring, #16109)
    telemetry_path = (
        str(settings.telemetry_path) if settings.telemetry_path is not None else None
    )
    strict_wiring_flags = (
        dict(settings.strict_wiring_flags or {}) if telemetry_path else None
    )
    frame_times_s = (
        [float(swing.time_s(k)) for k in indices] if telemetry_path else None
    )
    return WorkerJob(
        bundle_path=str(bundle_path),
        q_path=str(q_path),
        indices=list(indices),
        views=list(settings.views),
        width=settings.width,
        height=settings.height,
        lookat_m=list(settings.lookat_m),
        distance_m=settings.distance_m,
        out_dir=str(frames),
        glyphs_path=str(glyphs_path) if glyphs_path else None,
        lookats={
            v: [list(p) for p in points]
            for v, points in view_lookats(settings, indices, swing).items()
        },
        ball=swing.ball.to_dict() if swing.ball is not None else None,
        ball_visible=visible,
        appearance=settings.appearance,
        axial_path=str(axial_path) if axial_path else None,
        shading=shading,
        depth_positions=depth_request(swing, settings, indices),
        lighting=settings.lighting.to_dict() if settings.lighting else None,
        history_path=history_path,
        history=history,
        ball_flight=ball_flight,
        closed_loop_grip=settings.closed_loop_grip,
        telemetry_path=telemetry_path,
        strict_wiring_flags=strict_wiring_flags,
        frame_times_s=frame_times_s,
    )


def run_worker(
    command: Sequence[str], job: WorkerJob, work: Path, env: dict[str, str]
) -> None:
    """Run ``command`` with the job file; raise ``RuntimeError`` with its log on failure."""
    job_file = work / "job.json"
    job.dump(job_file)
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [*command, str(job_file)],
        capture_output=True,
        text=True,
        timeout=WORKER_TIMEOUT_S,
        check=False,
        cwd=REPO_ROOT,
        env=env,
    )
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr)[-2000:]
        raise RuntimeError(f"render worker failed (rc={proc.returncode}):\n{tail}")


class FrameTiles(dict[str, Image8]):
    """``{view: RGB frame}`` that also carries the scene depth per view (metres)."""

    def __init__(self, tiles: dict[str, Image8]) -> None:
        super().__init__(tiles)
        self.depth_m: dict[str, np.ndarray] = {}


def read_frames(job: WorkerJob) -> Iterator[dict[str, Image8]]:
    """Yield the worker's frames in index order, with depth where it wrote any."""
    wanted = job.depth_positions
    for pos in range(len(job.indices)):
        tiles = FrameTiles({v: np.load(job.frame_path(v, pos)) for v in job.views})
        if wanted and wanted[pos]:
            paths = {v: job.depth_path(v, pos) for v in job.views}
            tiles.depth_m.update(
                {v: np.load(p) for v, p in paths.items() if p.exists()}
            )
        yield tiles


def render_in_worker(
    command: Sequence[str],
    swing: SwingInput,
    settings: ExportSettings,
    indices: Sequence[int],
    overlay: OverlayFeed | None,
    env: dict[str, str],
    recorder: BuildRecorder,
) -> Iterator[dict[str, Image8]]:
    """Stage a job, run the worker, then stream its frames."""
    with tempfile.TemporaryDirectory(prefix="native_viewer_") as tmp:
        work = Path(tmp)
        job = stage_job(swing, settings, indices, overlay, work)
        run_worker(command, job, work, env)
        recorder.record(ModelBuild.read(Path(job.out_dir)))
        yield from read_frames(job)


_URDF_SNIPPET = (
    "import json, sys\n"
    "from src.engines.physics_engines.drake.python.full_body_urdf import "
    "export_full_body_urdf\n"
    "xml, meta = export_full_body_urdf(sys.stdin.buffer.read())\n"
    "sys.stdout.write(json.dumps({'xml': xml, 'meta': meta}))\n"
)


def export_urdf(spec_bytes: bytes) -> tuple[str, dict[str, Any]]:
    """Full-body URDF text and sidecar, built in a child with the repo import paths.

    The legacy ``shared.python`` aliases only resolve when ``src`` leads
    ``PYTHONPATH`` from interpreter start, so the export runs out of process.
    """
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-c", _URDF_SNIPPET],
        input=spec_bytes,
        capture_output=True,
        timeout=600,
        check=False,
        cwd=REPO_ROOT,
        env=worker_env(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"URDF export failed:\n{proc.stderr.decode()[-2000:]}")
    doc = json.loads(proc.stdout.decode())
    return str(doc["xml"]), dict(doc["meta"])
