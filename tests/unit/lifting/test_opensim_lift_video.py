"""OpenSim integration tests for lift video rendering (OSL-8, #13045)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.msk_lift_video import (
    LIFT_RENDER_TIMEOUT_S,
    LiftVideoConfig,
    _worker_popen_kwargs,
    generate_contact_sheet,
    lift_video_schedule,
    render_opensim_lift_video,
    solve_full_lift_motion_and_muscles,
)

_REPO = Path(__file__).resolve().parents[3]
IK_ID_RECEIPTS_PATH = (
    _REPO / "docs/development/lifting/evidence/opensim_ik_id/receipts.json"
)

pytestmark = pytest.mark.unit

# The lane runs pytest with ``--timeout=300 --timeout-method=thread``, which
# answers an expired watchdog by killing the whole pytest-xdist worker: a render
# still running then reads as ``worker 'gwN' crashed`` with its output destroyed.
# The render budget must stay inside the watchdog so the render is what stops.
SMOKE_RENDER_TIMEOUT_S = 240.0
SMOKE_WATCHDOG_TIMEOUT_S = 300.0


def _real_opensim() -> None:
    from tests.helpers.opensim_support import require_opensim

    osim = require_opensim()
    if not hasattr(osim, "__file__"):
        pytest.skip("opensim in sys.modules is a test double, not the real package")


def _require_body() -> None:
    from src.engines.physics_engines.opensim.python.musculoskeletal_swing import (
        resolve_base_model,
    )

    try:
        resolve_base_model()
    except FileNotFoundError as exc:
        pytest.skip(f"muscle-bearing body not available: {exc}")


def _require_display_tools() -> None:
    import shutil

    for tool in ("xvfb-run", "xwd", "xwininfo"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} is not installed (needed for virtual display capture)")


def test_require_display_tools_skips_when_tool_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    def fake_which(tool: str) -> str | None:
        if tool == "xwininfo":
            return None
        return f"/usr/bin/{tool}"

    monkeypatch.setattr(shutil, "which", fake_which)
    with pytest.raises(pytest.skip.Exception, match="xwininfo is not installed"):
        _require_display_tools()


def test_bench_press_unavailable_status(tmp_path: Path) -> None:
    """Bench press video export reports unavailable without invoking OpenSim."""
    result = render_opensim_lift_video(
        LiftVideoConfig(lift="bench_press"),
        out_path=tmp_path / "bench.mp4",
    )
    assert result["status"] == "unavailable"
    assert "supine" in result["reason"]


def test_generate_contact_sheet_dimensions(tmp_path: Path) -> None:
    """Contact sheet arranges 6 frames into a 2x3 grid with correct dimensions."""
    frames = [np.full((100, 150, 3), i * 40, dtype=np.uint8) for i in range(6)]
    out_sheet = tmp_path / "sheet.png"
    result_path = generate_contact_sheet(frames, out_sheet, count=6)
    assert result_path.is_file()
    import imageio.v2 as imageio

    img = imageio.imread(str(result_path))
    assert img.shape == (200, 450, 3)


def test_generate_contact_sheet_samples_osl4_window(tmp_path: Path) -> None:
    """Contact sheet biases two panels to the OSL-4 force window when indices are given."""
    # Distinct solid colors per frame so sampled panels are identifiable.
    frames = [np.full((80, 120, 3), (i * 35) % 256, dtype=np.uint8) for i in range(20)]
    window_indices = tuple(range(8, 14))
    out_sheet = tmp_path / "sheet_window.png"
    generate_contact_sheet(
        frames,
        out_sheet,
        count=6,
        window_frame_indices=window_indices,
    )
    import imageio.v2 as imageio

    sheet = imageio.imread(str(out_sheet))
    assert sheet.shape == (160, 360, 3)

    w_start, w_end = window_indices[0], window_indices[-1]
    w_mid1 = w_start + (w_end - w_start) // 3
    w_mid2 = w_start + 2 * (w_end - w_start) // 3
    expected_indices = (0, w_start // 2, w_mid1, w_mid2, w_end + (19 - w_end) // 2, 19)
    for panel, frame_idx in enumerate(expected_indices):
        row, col = panel // 3, panel % 3
        patch = sheet[
            row * 80 : (row + 1) * 80,
            col * 120 : (col + 1) * 120,
            :,
        ]
        assert np.all(patch == frames[frame_idx])


@pytest.mark.requires_opensim
def test_marker_set_cleared_for_showcase() -> None:
    """Experimental and tracking markers are cleared so floating red spheres are not rendered."""
    _real_opensim()
    _require_body()
    from src.engines.physics_engines.opensim.python.musculoskeletal_swing import (
        resolve_base_model,
    )
    from src.shared.python.engine_core.opensim_runtime import import_opensim

    osim = import_opensim()
    base_model = resolve_base_model()
    model = osim.Model(str(base_model))
    initial_markers = model.getMarkerSet().getSize()
    assert initial_markers > 0

    model.updMarkerSet().clearAndDestroy()
    assert model.getMarkerSet().getSize() == 0


@pytest.mark.requires_opensim
@pytest.mark.headless_safe
@pytest.mark.timeout(SMOKE_WATCHDOG_TIMEOUT_S)
def test_headless_lift_video_render_smoke(tmp_path: Path) -> None:
    """Renders a 2-frame smoke clip headless and verifies model occupies frame."""
    _real_opensim()
    _require_body()
    _require_display_tools()

    out_mp4 = tmp_path / "squat_smoke.mp4"
    result = render_opensim_lift_video(
        LiftVideoConfig(
            lift="squat",
            view="side",
            fps=60,
            speed=1.0,
            overlay="forces",
            timeout_s=SMOKE_RENDER_TIMEOUT_S,
        ),
        out_path=out_mp4,
        frames=2,
    )
    assert out_mp4.is_file()
    assert result["frames"] == 2
    assert result["lift"] == "squat"
    assert result["view"] == "side"
    assert result["status"] == "rendered"


@pytest.mark.requires_opensim
@pytest.mark.headless_safe
@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "lift",
    [
        "deadlift",
        "clean_and_jerk",
        pytest.param(
            "snatch",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "Measured max bar error 60.5 mm exceeds OSL-3 short-window receipt "
                    "57.9 mm at window end during full-motion retargeting (#13045)"
                ),
            ),
        ),
        pytest.param(
            "squat",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "Measured max bar error 13.9 mm exceeds OSL-3 short-window receipt "
                    "1.9 mm during dynamic squatting (#13045)"
                ),
            ),
        ),
    ],
)
def test_bar_body_origin_matches_bundle(lift: str) -> None:
    """Compare barbell body origin against bundle bar position for >= 3 frames."""
    import json

    from src.shared.python.lifting.bundle_targets import IK_LANDMARKS, lift_targets
    from src.shared.python.lifting.bundles import SAME_INPUT_LIFT_BUNDLES

    _real_opensim()
    _require_body()

    receipt = json.loads(IK_ID_RECEIPTS_PATH.read_text(encoding="utf-8"))

    receipt_err = float(
        receipt["lifts"][lift]["ik_id"]["ik"]["marker_error"]["per_marker_max_m"]["bar"]
    )

    bundle_path = SAME_INPUT_LIFT_BUNDLES[lift]
    assert bundle_path is not None
    window_targets = lift_targets(lift, bundle_path, stride=5)

    full_targets, build_full, full_ik, _, _, _, window_s, _ = (
        solve_full_lift_motion_and_muscles(lift, stride=5)
    )

    sched, q_interp, _ = lift_video_schedule(
        full_targets.time_s, full_ik.q, fps=60, speed=1.0
    )

    model = build_full.model
    model.updMarkerSet().clearAndDestroy()
    coords = model.getCoordinateSet()
    state = model.initSystem()
    bar_body = model.getBodySet().get("barbell")

    t_start, t_end = window_s
    t_samples = [t_start, (t_start + t_end) / 2.0, t_end]
    measured_errors: list[float] = []

    for t_test in t_samples:
        f_idx = int(np.argmin(np.abs(sched.sample_times_s - t_test)))
        t_actual = float(sched.sample_times_s[f_idx])
        for name, val in zip(full_ik.coordinates, q_interp[f_idx], strict=True):
            coords.get(name).setValue(state, float(val), False)
        model.realizePosition(state)
        sim_bar = np.array(
            [bar_body.getPositionInGround(state).get(i) for i in range(3)]
        )

        t_rel = float(np.clip(t_actual - t_start, 0.0, window_targets.time_s[-1]))
        w_idx = int(np.argmin(np.abs(window_targets.time_s - t_rel)))
        bundle_bar = window_targets.positions_m[w_idx, IK_LANDMARKS.index("bar")]
        err = float(np.linalg.norm(sim_bar - bundle_bar))
        measured_errors.append(err)

    assert len(measured_errors) >= 3
    max_err = max(measured_errors)
    assert max_err <= receipt_err + 1e-4, (
        f"{lift}: max measured bar error {max_err * 1000:.2f} mm > receipt {receipt_err * 1000:.2f} mm"
    )


class _FakeRenderWorker:
    """Stand-in for the ``xvfb-run`` render worker spawned by Popen.

    Records the wall-clock budget handed to ``communicate`` and how the caller
    tried to stop the process, so the budget contract is observable without
    OpenSim, Xvfb or a display.
    """

    instances: list[_FakeRenderWorker] = []

    def __init__(
        self,
        args: Any,
        *,
        hang: bool = False,
        captured_stdout: str = "",
        captured_stderr: str = "",
        returncode: int = 0,
        **kwargs: Any,
    ) -> None:
        self.args = list(args)
        self.kwargs = kwargs
        self.pid = 4242
        self.returncode: int | None = None
        self.hang = hang
        self.captured = (captured_stdout, captured_stderr)
        self.final_returncode = returncode
        self.communicate_timeouts: list[float | None] = []
        self.kills = 0
        _FakeRenderWorker.instances.append(self)

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        self.communicate_timeouts.append(timeout)
        if self.hang and timeout is not None:
            # Mirrors CPython: the pipes' partial read travels on the exception.
            raise subprocess.TimeoutExpired(
                self.args, timeout, output=self.captured[0], stderr=self.captured[1]
            )
        if self.returncode is None:
            self.returncode = self.final_returncode
        return self.captured

    def kill(self) -> None:
        self.kills += 1
        self.hang = False
        self.returncode = -9

    def terminate(self) -> None:
        self.hang = False
        self.returncode = -15

    def wait(self, timeout: float | None = None) -> int | None:
        if self.returncode is None:
            self.returncode = self.final_returncode
        return self.returncode


def _install_render_worker(monkeypatch: pytest.MonkeyPatch, **behaviour: Any) -> None:
    """Route the lift render spawn to a fake process, recorded on the class."""

    def factory(args: Any, **kwargs: Any) -> _FakeRenderWorker:
        return _FakeRenderWorker(args, **behaviour, **kwargs)

    _FakeRenderWorker.instances = []
    monkeypatch.setattr(subprocess, "Popen", factory)
    monkeypatch.setenv("UPSTREAMDRIFT_MSK_BASE_MODEL", "unused.osim")


def _squat_config(**overrides: Any) -> LiftVideoConfig:
    """Render config for the fake-worker tests; bench press never spawns."""
    return LiftVideoConfig(lift="squat", **overrides)


def test_render_worker_pythonpath_excludes_parent_stdlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#13896: worker PYTHONPATH holds only repo roots, never stdlib/lib-dynload."""
    import sysconfig

    _install_render_worker(monkeypatch)

    with pytest.raises(RuntimeError, match="no result.json"):
        render_opensim_lift_video(_squat_config(), out_path=tmp_path / "squat.mp4")

    assert len(_FakeRenderWorker.instances) == 1
    env = _FakeRenderWorker.instances[0].kwargs["env"]
    entries = [p for p in env["PYTHONPATH"].split(os.pathsep) if p]
    paths = sysconfig.get_paths()
    banned = {Path(paths["stdlib"]), Path(paths["platstdlib"])}
    for entry in entries:
        assert Path(entry) not in banned
        assert Path(entry).name != "lib-dynload"
    assert str(_REPO) in entries
    assert env["NATIVE_VIEWER_XVFB"] == "1"
    assert env["UPSTREAMDRIFT_MSK_BASE_MODEL"] == "unused.osim"


def test_xvfb_render_limits_software_raster_threads_in_child_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared runner's GL defaults must not fan out across the machine."""
    _install_render_worker(monkeypatch)
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "0")
    monkeypatch.setenv("LP_NUM_THREADS", "64")
    with pytest.raises(RuntimeError, match="no result.json"):
        render_opensim_lift_video(_squat_config(), out_path=tmp_path / "squat.mp4")
    env = _FakeRenderWorker.instances[0].kwargs["env"]
    assert (env["LIBGL_ALWAYS_SOFTWARE"], env["LP_NUM_THREADS"]) == ("1", "1")
    assert (os.environ["LIBGL_ALWAYS_SOFTWARE"], os.environ["LP_NUM_THREADS"]) == (
        "0",
        "64",
    )


def test_render_passes_its_budget_to_the_worker_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The configured budget must actually bound the wait on the render worker."""
    _install_render_worker(monkeypatch)

    with pytest.raises(RuntimeError, match="no result.json"):
        render_opensim_lift_video(
            _squat_config(timeout_s=7.5),
            out_path=tmp_path / "squat.mp4",
        )

    assert _FakeRenderWorker.instances[0].communicate_timeouts == [7.5]


def test_overrun_stops_the_whole_render_worker_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An over-budget render must die with the Xvfb server it spawned.

    ``xvfb-run`` is only the wrapper, so signalling it alone can leave both it
    and the Python worker holding a display and CPU on the shared fleet runner.
    """
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(
        os, "killpg", lambda pid, sig: killed.append((pid, sig)), raising=False
    )
    _install_render_worker(
        monkeypatch,
        hang=True,
        captured_stdout="solving squat motion",
        captured_stderr="xvfb-run: waiting for display",
    )

    with pytest.raises(RuntimeError, match=r"exceeded its 30 s budget") as excinfo:
        render_opensim_lift_video(
            _squat_config(timeout_s=30.0),
            out_path=tmp_path / "squat.mp4",
        )

    worker = _FakeRenderWorker.instances[0]
    assert killed == [(worker.pid, 9)]
    assert "solving squat motion" in str(excinfo.value)
    assert "xvfb-run: waiting for display" in str(excinfo.value)


def test_overrun_falls_back_to_killing_the_wrapper_without_killpg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no ``os.killpg``; the wrapper itself must still be killed."""
    monkeypatch.delattr(os, "killpg", raising=False)
    _install_render_worker(
        monkeypatch,
        hang=True,
        captured_stdout="retargeting deadlift",
        captured_stderr="simbody: frame 12",
    )

    with pytest.raises(RuntimeError, match="budget") as excinfo:
        render_opensim_lift_video(
            _squat_config(timeout_s=30.0),
            out_path=tmp_path / "squat.mp4",
        )

    worker = _FakeRenderWorker.instances[0]
    assert worker.kills == 1
    assert "retargeting deadlift" in str(excinfo.value)
    assert "simbody: frame 12" in str(excinfo.value)


def test_worker_popen_kwargs_isolate_the_process_group_only_on_posix() -> None:
    """``start_new_session`` is POSIX-only, so the group seam is platform-gated."""
    assert _worker_popen_kwargs("posix") == {"start_new_session": True}
    for non_posix in ("nt", "java"):
        assert _worker_popen_kwargs(non_posix) == {}


def test_ci_render_budget_is_ordered_inside_its_watchdog() -> None:
    """The render must be stopped before pytest-timeout kills the xdist worker.

    Regression guard for the main-red at ``a54b360a``: the smoke render had a
    180 s thread-method watchdog while the worker was allowed 1800 s, so an
    overrun killed the worker (``worker 'gw4' crashed while running …``).
    """
    watchdogs = [
        mark
        for mark in vars(test_headless_lift_video_render_smoke)["pytestmark"]
        if mark.name == "timeout"
    ]
    assert len(watchdogs) == 1
    assert float(watchdogs[0].args[0]) == SMOKE_WATCHDOG_TIMEOUT_S
    assert 0 < SMOKE_RENDER_TIMEOUT_S < SMOKE_WATCHDOG_TIMEOUT_S
    assert SMOKE_WATCHDOG_TIMEOUT_S < LIFT_RENDER_TIMEOUT_S


def test_worker_env_restores_interpreter_libdir_after_opensim_clobber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#13896: opensim's Linux ``__init__`` sets ``LD_LIBRARY_PATH = PATH``.

    A worker spawned after ``import opensim`` must still load its own
    ``libpython`` (not the system one), so the interpreter's lib dir leads.
    setup-python builds are relocated: ``LIBDIR`` names the build prefix, so
    the lib dir comes from ``base_prefix``.
    """
    from src.tools.native_viewer_export.backends._subprocess import (
        with_interpreter_libdir,
    )

    monkeypatch.chdir(tmp_path)  # relative prefix: no drive colon on Windows
    lib = Path("pfx") / "lib"
    lib.mkdir(parents=True)
    (lib / "libpython3.12.so.1.0").write_bytes(b"")
    shared = {
        "LIBDIR": "/opt/hostedtoolcache/Python/3.12.15/x64/lib",
        "Py_ENABLE_SHARED": 1,
        "INSTSONAME": "libpython3.12.so.1.0",
    }
    kw: dict[str, Any] = {
        "platform": "linux",
        "config": shared.get,
        "base_prefix": "pfx",
    }
    libdir = lib.as_posix()

    env = with_interpreter_libdir({"LD_LIBRARY_PATH": "/usr/bin:/bin"}, **kw)
    assert env["LD_LIBRARY_PATH"] == f"{libdir}:/usr/bin:/bin"
    assert with_interpreter_libdir({}, **kw)["LD_LIBRARY_PATH"] == libdir

    present = {"LD_LIBRARY_PATH": f"{libdir}:/x"}
    assert with_interpreter_libdir(present, **kw) == present

    static = {**shared, "Py_ENABLE_SHARED": 0}
    assert with_interpreter_libdir({}, **{**kw, "config": static.get}) == {}
    assert with_interpreter_libdir({}, **{**kw, "platform": "win32"}) == {}
    missing = {**kw, "base_prefix": "nowhere"}
    assert with_interpreter_libdir({}, **missing) == {}


def test_worker_env_applies_interpreter_libdir(monkeypatch: pytest.MonkeyPatch) -> None:
    """#13896: ``worker_env`` routes through the LIBDIR guard."""
    from src.tools.native_viewer_export.backends import _subprocess

    seen: list[dict[str, str]] = []

    def spy(env: dict[str, str], **_kw: object) -> dict[str, str]:
        seen.append(env)
        return {**env, "SPY": "1"}

    monkeypatch.setattr(_subprocess, "with_interpreter_libdir", spy)
    assert _subprocess.worker_env()["SPY"] == "1"
    assert len(seen) == 1


@pytest.mark.parametrize("phase", ["stalled", "preparing", "capturing"])
def test_stalled_visualizer_retries_once_inside_original_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """Recover a stuck native handshake without restarting a slow motion solve."""
    from src.engines.physics_engines.opensim.python import msk_lift_video as video

    killed = []
    clock = [100.0]
    starting = phase == "stalled"
    monkeypatch.setattr(video, "monotonic", lambda: clock[0], raising=False)
    monkeypatch.setattr(
        os, "killpg", lambda pid, sig: killed.append(pid), raising=False
    )
    _install_render_worker(monkeypatch)
    attempts: list[float] = []

    def communicate(worker: _FakeRenderWorker, timeout: float) -> tuple[str, str]:
        if worker is _FakeRenderWorker.instances[-1] and (
            not killed or len(_FakeRenderWorker.instances) == 2
        ):
            attempts.append(timeout)
            if len(attempts) == 1 or (not starting and sum(attempts) < 240):
                marker = Path(worker.args[-1]).with_suffix(".starting")
                if starting:
                    marker.write_text(str(clock[0]))
                clock[0] += timeout
                if phase == "capturing":
                    # Initialization begins just before halfway and completes
                    # before the next check. Frame capture uses the rest.
                    if len(attempts) == 1:
                        marker.write_text(str(clock[0] - 10))
                    else:
                        marker.unlink(missing_ok=True)
                raise subprocess.TimeoutExpired(worker.args, timeout)
        worker.returncode = 0
        return "", ""

    monkeypatch.setattr(_FakeRenderWorker, "communicate", communicate)
    with pytest.raises(RuntimeError, match="no result.json"):
        render_opensim_lift_video(_squat_config(timeout_s=240), tmp_path / "squat.mp4")
    workers = _FakeRenderWorker.instances
    assert attempts[0] == 120
    if starting:
        assert killed == [workers[0].pid] and len(workers) == 2
        assert attempts == [120, 120]
        assert workers[1].kwargs["env"]["GALLIUM_DRIVER"] == "softpipe"
    else:
        assert not killed and len(workers) == 1
        assert sum(attempts) == 240


@pytest.mark.parametrize("start_s", [105.0, 135.0])
@pytest.mark.parametrize("retry_hangs", [False, True])
def test_late_simbody_stall_shares_deadline_with_one_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_s: float, retry_hangs: bool
) -> None:
    """A young or absent marker at halfway must not disable recovery (#18104)."""
    from src.engines.physics_engines.opensim.python import msk_lift_video as video

    clock = [0.0]
    stopped: list[float] = []
    retry_budgets: list[float] = []
    _install_render_worker(monkeypatch)
    monkeypatch.setattr(video, "monotonic", lambda: clock[0])

    def stop(worker: _FakeRenderWorker) -> None:
        stopped.append(clock[0])
        worker.kill()

    def communicate(worker: _FakeRenderWorker, timeout: float) -> tuple[str, str]:
        if worker.kills:
            return "", ""
        if worker is not _FakeRenderWorker.instances[0]:
            retry_budgets.append(timeout)
            if not retry_hangs:
                worker.returncode = 0
                return "", ""
        clock[0] += timeout
        if clock[0] >= start_s:
            Path(worker.args[-1]).with_suffix(".starting").write_text(str(start_s))
        raise subprocess.TimeoutExpired(worker.args, timeout)

    monkeypatch.setattr(video, "_stop_worker_group", stop)
    monkeypatch.setattr(_FakeRenderWorker, "communicate", communicate)
    cfg = _squat_config(timeout_s=240)
    cmd = ["worker", str(tmp_path / "job.json")]
    if retry_hangs:
        with pytest.raises(RuntimeError, match="exceeded its 240 s budget"):
            video._run_render_worker(cmd, {}, cfg)
        assert clock[0] == 240
    else:
        video._run_render_worker(cmd, {}, cfg)
    assert len(_FakeRenderWorker.instances) == 2
    assert start_s + 30 <= stopped[0] <= start_s + 35
    assert retry_budgets == [240 - stopped[0]]
    assert len(stopped) == (2 if retry_hangs else 1)
