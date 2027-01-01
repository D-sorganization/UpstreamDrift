"""Headless OpenSim barbell lift video rendering (OSL-8, #13045).

Public entry points re-export framing and motion helpers and spawn the xvfb
render worker for MP4 export and contact sheets.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from time import monotonic
from typing import Any

import numpy as np

from src.engines.physics_engines.opensim.python.msk_lift_video_framing import (
    BARBELL_LIFTS,
    LIFT_OVERLAYS,
    LIFT_RENDER_TIMEOUT_S,
    LIFT_VIEWS,
    SETTLE_S,
    UI_STRIP_PX,
    VIEWER_FOV_Y_RAD,
    LiftVideoConfig,
    compute_lift_framing,
    draw_lift_legend,
    extract_lift_wrenches,
    lift_camera_transforms,
    lift_video_schedule,
    muscle_color_rgb,
    pinhole_for_lifting_view,
)
from src.engines.physics_engines.opensim.python.msk_lift_video_motion import (
    solve_full_lift_motion_and_muscles,
    solve_full_lift_motion_targets,
    solve_lift_motion_and_muscles,
)
from src.engines.physics_engines.opensim.python.musculoskeletal_swing import (
    resolve_base_model,
)
from src.shared.python.core.process_safety import managed_popen
from src.tools.native_viewer_export.backends._subprocess import worker_env

__all__ = [
    "BARBELL_LIFTS",
    "LIFT_OVERLAYS",
    "LIFT_RENDER_TIMEOUT_S",
    "LIFT_VIEWS",
    "SETTLE_S",
    "UI_STRIP_PX",
    "VIEWER_FOV_Y_RAD",
    "LiftVideoConfig",
    "compute_lift_framing",
    "draw_lift_legend",
    "extract_lift_wrenches",
    "generate_contact_sheet",
    "lift_camera_transforms",
    "lift_video_schedule",
    "muscle_color_rgb",
    "pinhole_for_lifting_view",
    "render_opensim_lift_video",
    "solve_full_lift_motion_and_muscles",
    "solve_full_lift_motion_targets",
    "solve_lift_motion_and_muscles",
]

_SIGKILL: int = getattr(signal, "SIGKILL", 9)
_WORKER_DRAIN_TIMEOUT_S: float = 5.0
_STARTUP_RECHECK_S = 5.0


def _worker_popen_kwargs(platform_name: str = os.name) -> dict[str, bool]:
    """Popen kwargs that put the render wrapper in its own process group.

    ``start_new_session`` is POSIX-only; requesting it elsewhere is rejected by
    :class:`subprocess.Popen`, and the group kill is unavailable there too.
    """
    return {"start_new_session": True} if platform_name == "posix" else {}


def _stop_worker_group(proc: subprocess.Popen[str]) -> None:
    """Stop the render worker together with everything ``xvfb-run`` spawned.

    ``xvfb-run`` starts the Xvfb server and the Python worker as children and
    does not forward a kill to them, so stopping only the wrapper would leave
    them holding a display and CPU on the shared fleet runner.
    """
    killpg = getattr(os, "killpg", None)
    if killpg is not None:
        try:
            killpg(proc.pid, _SIGKILL)
            return
        except OSError:
            pass
    proc.kill()


def _worker_log_after_overrun(
    exc: subprocess.TimeoutExpired, proc: subprocess.Popen[str]
) -> tuple[str, str]:
    """Recover the render worker log for an over-budget render.

    A drain after the kill normally yields the whole log; ``TimeoutExpired``
    carries whatever the pipes had already read. Losing both is what made an
    overrun unreportable, so prefer the drain and fall back to the exception.
    """
    try:
        drained = proc.communicate(timeout=_WORKER_DRAIN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        drained = ("", "")
    partial = (
        exc.output if isinstance(exc.output, str) else "",
        exc.stderr if isinstance(exc.stderr, str) else "",
    )
    return (drained[0] or partial[0], drained[1] or partial[1])


def generate_contact_sheet(
    frames_or_video: Path | Sequence[np.ndarray],
    out_path: Path,
    count: int = 6,
    window_frame_indices: Sequence[int] | None = None,
) -> Path:
    """Generate a 2x3 contact sheet of 6 representative frames.

    When ``window_frame_indices`` is provided, ensures at least 2 frames capture
    the active OSL-4 window with visible force overlays and muscle activations.
    """
    import imageio.v2 as imageio

    if isinstance(frames_or_video, Path):
        reader = imageio.get_reader(str(frames_or_video))
        all_frames = list(reader)  # type: ignore[call-overload]
        reader.close()
    else:
        all_frames = list(frames_or_video)

    total = len(all_frames)
    if (
        window_frame_indices is not None
        and len(window_frame_indices) > 0
        and count == 6
        and total >= 6
    ):
        w_start = int(window_frame_indices[0])
        w_end = int(window_frame_indices[-1])
        w_mid1 = w_start + (w_end - w_start) // 3
        w_mid2 = w_start + 2 * (w_end - w_start) // 3
        pre1 = 0
        pre2 = w_start // 2
        post1 = w_end + (total - 1 - w_end) // 2
        post2 = total - 1
        step_indices = np.array([pre1, pre2, w_mid1, w_mid2, post1, post2], dtype=int)
    else:
        step_indices = np.linspace(0, total - 1, count, dtype=int)

    frames = [all_frames[i] for i in step_indices]

    row0 = np.concatenate(frames[:3], axis=1)
    row1 = np.concatenate(frames[3:6], axis=1)
    sheet = np.concatenate([row0, row1], axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(str(out_path), sheet)
    return out_path


def _run_render_worker(
    cmd: list[str], env: dict[str, str], cfg: LiftVideoConfig
) -> None:
    """Run the render worker under the display wrapper, bounded by ``cfg.timeout_s``.

    ``xvfb-run`` is only a wrapper, so the group kill also stops the Xvfb server
    and Python worker it spawned; otherwise they keep holding a display and CPU on
    the shared fleet runner long after the render was abandoned.
    """
    deadline = monotonic() + cfg.timeout_s
    if _attempt_render(cmd, env, cfg, deadline, probe=cfg.timeout_s >= 120):
        return
    # The first process group is reaped. Use a fresh display and Mesa's
    # non-LLVM software driver for one retry within the original deadline.
    fallback = dict(env, GALLIUM_DRIVER="softpipe", MESA_SHADER_CACHE_DISABLE="true")
    _attempt_render(cmd, fallback, cfg, deadline, probe=False)


def _stalled_start(job: Path) -> bool:
    """Only abandon a native initialization that has lasted at least 30 s."""
    try:
        started = float(job.with_suffix(".starting").read_text(encoding="ascii"))
    except (OSError, ValueError):
        return False  # no marker, concurrent removal or incomplete write
    return monotonic() - started >= 30


def _attempt_render(
    cmd: list[str],
    env: dict[str, str],
    cfg: LiftVideoConfig,
    deadline: float,
    *,
    probe: bool,
) -> bool:
    """Return False only after stopping a stalled first visualizer."""
    if monotonic() >= deadline:
        raise RuntimeError("Lift render worker exhausted its startup budget")
    with managed_popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **_worker_popen_kwargs(),
    ) as proc:
        try:
            remaining = (
                cfg.timeout_s
                if cfg.timeout_s < 120
                else max(0.0, deadline - monotonic())
            )
            wait = remaining / 2 if probe else remaining
            while True:
                try:
                    stdout, stderr = proc.communicate(timeout=wait)
                    break
                except subprocess.TimeoutExpired as expired:
                    if not probe or monotonic() >= deadline:
                        raise
                    if _stalled_start(Path(cmd[-1])):
                        _stop_worker_group(proc)
                        _worker_log_after_overrun(expired, proc)
                        return False
                    # Motion preparation can run past halfway. Keep looking
                    # for a stalled handshake without extending the deadline.
                    wait = min(_STARTUP_RECHECK_S, max(0.0, deadline - monotonic()))
        except subprocess.TimeoutExpired as exc:
            _stop_worker_group(proc)
            stdout, stderr = _worker_log_after_overrun(exc, proc)
            raise RuntimeError(
                f"Lift render worker exceeded its {cfg.timeout_s:g} s budget for "
                f"{cfg.lift} ({cfg.view} view); its process group was stopped.\n"
                f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            ) from exc

    if proc.returncode != 0:
        raise RuntimeError(
            f"Lift render worker failed (code {proc.returncode}):\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )

    return True


def render_opensim_lift_video(
    cfg: LiftVideoConfig,
    out_path: Path | str,
    frames: int | None = None,
    sheet_path: Path | str | None = None,
) -> dict[str, Any]:
    """Render a headless OpenSim barbell lift video.

    ``cfg.timeout_s`` bounds the render worker's wall clock. On an overrun the
    worker's whole process group is stopped and its captured log is reported, so
    the caller gets a failure naming the budget instead of an abandoned render
    that keeps holding a display and CPU on the runner.
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if cfg.lift == "bench_press":
        return {
            "status": "unavailable",
            "lift": cfg.lift,
            "view": cfg.view,
            "frames": 0,
            "reason": (
                "bench press IK does not pose a supine lifter; "
                "standing posture on bench is unphysical"
            ),
        }

    # Execute render worker via subprocess under xvfb
    worker_script = Path(__file__).resolve().parent / "_msk_lift_render_worker.py"
    with tempfile.TemporaryDirectory(prefix="ud_lift_render_") as tmp:
        work_dir = Path(tmp)
        job_doc = {
            "lift": cfg.lift,
            "view": cfg.view,
            "fps": cfg.fps,
            "speed": cfg.speed,
            "overlay": cfg.overlay,
            "width": cfg.width,
            "height": cfg.height,
            "frames": frames,
            "out_path": str(out_file),
            "sheet_path": str(sheet_path) if sheet_path else None,
        }
        job_file = work_dir / "job.json"
        job_file.write_text(json.dumps(job_doc), encoding="utf-8")

        cmd = [
            "xvfb-run",
            "-a",
            "-s",
            "-screen 0 1280x960x24",
            sys.executable,
            str(worker_script),
            str(job_file),
        ]
        env = worker_env()
        if "UPSTREAMDRIFT_MSK_BASE_MODEL" not in env:
            try:
                env["UPSTREAMDRIFT_MSK_BASE_MODEL"] = str(resolve_base_model())
            except FileNotFoundError:
                pass
        # Simbody opens its own GL context under Xvfb. BLAS and OpenMP limits
        # do not constrain Mesa's software raster threads on a shared host.
        env.update(
            NATIVE_VIEWER_XVFB="1", LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="1"
        )

        _run_render_worker(cmd, env, cfg)

        res_file = work_dir / "result.json"
        if not res_file.is_file():
            raise RuntimeError("Lift render worker produced no result.json")

        result: dict[str, Any] = json.loads(res_file.read_text(encoding="utf-8"))
        return result
