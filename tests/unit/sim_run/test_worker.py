"""Unit tests for sim_run isolated subprocess worker pool and lifecycle (Epic #14085 / #14088)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.shared.python.core.error_utils import SimulationBusyError
from src.sim_run.models import RunRequest
from src.sim_run.store import SimulationRunStore
from src.sim_run.worker import (
    ControlUnresponsiveError,
    EngineExecutionError,
    LinuxLimits,
    SimulationWorkerPool,
    UnsupportedEngineError,
    _require_control_response,
    _require_real_step,
    _require_runtime_version,
    _rows_differ,
    _runtime_engine_version,
    apply_linux_rlimits,
    reap_subprocess,
    run_simulation_job,
)


@pytest.fixture
def run_store(tmp_path: Path) -> SimulationRunStore:
    return SimulationRunStore(results_root=tmp_path / "sim_runs")


@pytest.fixture
def sample_request() -> RunRequest:
    return RunRequest(
        engine_type="pendulum",
        duration=1.0,
        timestep=0.01,
        initial_state={"q": [0.0, 0.0]},
        timeout_seconds=60.0,
    )


@pytest.mark.unit
def test_falsifying_uncooperative_worker_timeout_reaped_and_failed_timeout(
    run_store: SimulationRunStore, sample_request: RunRequest
) -> None:
    """Falsifying test: an uncooperative fixture worker exceeding timeout is killed, reaped, and failed:timeout."""
    record = run_store.create_run(sample_request)
    pool = SimulationWorkerPool(run_store, max_concurrency=1)
    uncoop_cmd = [
        sys.executable,
        "-c",
        "import time, signal\n"
        "hasattr(signal, 'SIGTERM') and signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "time.sleep(30)",
    ]
    cleaned = False

    def on_cleanup() -> None:
        nonlocal cleaned
        cleaned = True

    finished = pool.execute_run(
        record.run_id, worker_cmd=uncoop_cmd, timeout_seconds=0.3, on_cleanup=on_cleanup
    )

    assert (
        finished.status == "failed"
        and finished.error
        and finished.error.code == "timeout"
    )
    assert "exceeded wall-clock timeout" in finished.error.message and cleaned is True

    reloaded = run_store.get_run(record.run_id)
    assert (
        reloaded.status == "failed"
        and reloaded.error
        and reloaded.error.code == "timeout"
    )


@pytest.mark.unit
def test_worker_reaped_before_cleanup(
    run_store: SimulationRunStore, sample_request: RunRequest
) -> None:
    """Worker process must be strictly reaped before any cleanup occurs."""
    record = run_store.create_run(sample_request)
    pool = SimulationWorkerPool(run_store, max_concurrency=1)
    reaped_at_cleanup: list[bool] = []
    orig_reap, last_proc = reap_subprocess, []

    def mock_reap(proc: subprocess.Popen[Any], kill_timeout: float = 1.0) -> int:
        last_proc.append(proc)
        return orig_reap(proc, kill_timeout=kill_timeout)

    def on_cleanup() -> None:
        reaped_at_cleanup.append(bool(last_proc and last_proc[-1].poll() is not None))

    with patch("src.sim_run.worker.reap_subprocess", side_effect=mock_reap):
        pool.execute_run(
            record.run_id,
            worker_cmd=[sys.executable, "-c", "import sys; sys.exit(0)"],
            on_cleanup=on_cleanup,
        )

    assert reaped_at_cleanup == [True]


@pytest.mark.unit
def test_concurrency_bound(
    run_store: SimulationRunStore, sample_request: RunRequest
) -> None:
    """Pool enforces concurrency bound and rejects or blocks when saturated."""
    pool = SimulationWorkerPool(run_store, max_concurrency=1)
    rec1 = run_store.create_run(sample_request)
    rec2 = run_store.create_run(sample_request)
    sleep_cmd = [sys.executable, "-c", "import time; time.sleep(1.0)"]

    t1 = threading.Thread(
        target=pool.execute_run,
        args=(rec1.run_id,),
        kwargs={"worker_cmd": sleep_cmd, "timeout_seconds": 2.0},
    )
    t1.start()
    time.sleep(0.1)

    with pytest.raises(SimulationBusyError, match="Concurrency limit"):
        pool.execute_run(
            rec2.run_id, worker_cmd=sleep_cmd, timeout_seconds=2.0, block=False
        )
    t1.join()


@pytest.mark.unit
def test_successful_worker_execution(
    run_store: SimulationRunStore, sample_request: RunRequest
) -> None:
    """Valid worker execution produces succeeded status and populated ResultEnvelope."""
    rec = run_store.create_run(sample_request)
    fin = SimulationWorkerPool(run_store, max_concurrency=2).execute_run(rec.run_id)
    assert fin.status == "succeeded" and fin.result and fin.result.success
    assert fin.result.provenance.engine_type == "pendulum"
    assert fin.result.provenance.engine_version
    assert fin.result.provenance.engine_version != "1.0.0"
    assert fin.result.validation_status == "valid"


@pytest.mark.unit
def test_worker_nonzero_exit_failed(
    run_store: SimulationRunStore, sample_request: RunRequest
) -> None:
    """Non-zero worker exit code results in failed status with worker_error code."""
    rec = run_store.create_run(sample_request)
    fin = SimulationWorkerPool(run_store, max_concurrency=2).execute_run(
        rec.run_id,
        worker_cmd=[sys.executable, "-c", "import sys; sys.exit(2)"],
    )
    assert fin.status == "failed" and fin.error and fin.error.code == "worker_error"
    assert fin.error.details and fin.error.details.get("exit_code") == 2


@pytest.mark.unit
def test_linux_rlimits_contract() -> None:
    """apply_linux_rlimits documents behavior: applied on Linux, safe no-op on non-Linux."""
    limits = LinuxLimits(cpu_seconds=10, memory_bytes=1024 * 1024 * 512)
    assert apply_linux_rlimits(None) is False
    if sys.platform.startswith("linux"):
        mock_res = MagicMock()
        with patch.dict("sys.modules", {"resource": mock_res}):
            assert (
                apply_linux_rlimits(limits) is True
                and mock_res.setrlimit.call_count == 2
            )
    else:
        assert apply_linux_rlimits(limits) is False


@pytest.mark.unit
def test_run_simulation_job_direct(sample_request: RunRequest) -> None:
    """Direct execution records a real trajectory and the runtime engine version."""
    envelope = run_simulation_job(sample_request, run_id="run_direct_123")
    assert envelope.run_id == "run_direct_123" and envelope.success is True
    assert envelope.provenance.input_sha256 is not None
    assert envelope.provenance.engine_version
    assert envelope.provenance.engine_version != "1.0.0"
    assert envelope.validation_status == "unvalidated"
    rows = envelope.data["trajectory"]
    assert len(rows) == 101
    assert rows[-1][0] > rows[0][0]


@pytest.mark.unit
def test_run_simulation_job_rejects_engine_without_runtime() -> None:
    """An engine with no registered runtime fails loud instead of stamping valid."""
    request = RunRequest(engine_type="myosuite", duration=0.1, timestep=0.01)
    with pytest.raises(UnsupportedEngineError, match="myosuite"):
        run_simulation_job(request, run_id="run_unsupported")


@pytest.mark.unit
def test_worker_pool_marks_unsupported_engine_failed(
    run_store: SimulationRunStore,
) -> None:
    """The worker subprocess exits nonzero and writes no success envelope."""
    request = RunRequest(engine_type="myosuite", duration=0.1, timestep=0.01)
    record = run_store.create_run(request)
    finished = SimulationWorkerPool(run_store, max_concurrency=1).execute_run(
        record.run_id
    )
    assert finished.status == "failed"
    assert finished.error is not None and finished.error.code == "worker_error"
    assert finished.result is None


@pytest.mark.unit
def test_require_real_step_rejects_frozen_clock() -> None:
    """A step that never advances simulation time is not a real engine step."""
    rows = [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]]
    with pytest.raises(EngineExecutionError, match="advance"):
        _require_real_step("pendulum", rows, 1)


@pytest.mark.unit
def test_require_real_step_rejects_missing_steps() -> None:
    """A rollout shorter than the requested step count is refused."""
    with pytest.raises(EngineExecutionError, match="steps"):
        _require_real_step("pendulum", [[0.0, 0.0, 0.0]], 1)


@pytest.mark.unit
def test_require_real_step_rejects_non_finite_state() -> None:
    """A non-finite state is never reported as a successful simulation."""
    rows = [[0.0, 0.0, 0.0], [0.01, float("nan"), 0.0]]
    with pytest.raises(EngineExecutionError, match="finite"):
        _require_real_step("pendulum", rows, 1)


@pytest.mark.unit
def test_require_control_response_rejects_unresponsive_trajectory() -> None:
    """Success is refused when control input does not change the trajectory."""
    baseline = [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]
    with pytest.raises(ControlUnresponsiveError, match="respond"):
        _require_control_response("pendulum", baseline, baseline)
    with pytest.raises(ControlUnresponsiveError, match="respond"):
        _require_control_response("pendulum", baseline, None)


@pytest.mark.unit
def test_rows_differ_compares_state_not_time() -> None:
    """A shifted time column alone is not a control response."""
    left = [[0.0, 1.0], [0.1, 2.0]]
    right = [[0.0, 1.0], [0.2, 2.0]]
    assert _rows_differ(left, right) is False
    assert _rows_differ(left, [[0.0, 1.0], [0.1, 3.0]]) is True


@pytest.mark.unit
def test_runtime_engine_version_is_resolved_from_runtime() -> None:
    """In-repo engines report the shipped runtime version, never a stub."""
    from src.shared.python.version_info import resolve_app_version

    assert _runtime_engine_version("pendulum") == resolve_app_version()


@pytest.mark.unit
def test_pendulum_trajectory_responds_to_requested_control() -> None:
    """A requested torque must change the recorded trajectory, not just the clock."""
    zero_control = RunRequest(engine_type="pendulum", duration=0.1, timestep=0.01)
    torque_control = RunRequest(
        engine_type="pendulum",
        duration=0.1,
        timestep=0.01,
        control_inputs=[{"torques": [1.0, 1.0]}],
    )
    baseline = run_simulation_job(zero_control, run_id="run_zero_control")
    driven = run_simulation_job(torque_control, run_id="run_torque_control")
    left = np.asarray([row[1:] for row in baseline.data["trajectory"]], dtype=float)
    right = np.asarray([row[1:] for row in driven.data["trajectory"]], dtype=float)
    assert np.max(np.abs(left - right)) > 1e-6


@pytest.mark.unit
def test_run_simulation_job_requires_runtime_version() -> None:
    """Success is refused when the runtime reports no version."""
    with pytest.raises(EngineExecutionError, match="version"):
        _require_runtime_version("pendulum", None)


@pytest.mark.unit
def test_worker_does_not_inherit_mcp_stdin(
    run_store: SimulationRunStore, sample_request: RunRequest
) -> None:
    """Only the MCP server may read the host's stdio protocol stream."""
    record = run_store.create_run(sample_request)
    with patch("src.sim_run.worker.subprocess.Popen", wraps=subprocess.Popen) as spawn:
        SimulationWorkerPool(run_store).execute_run(
            record.run_id, worker_cmd=[sys.executable, "-c", "pass"]
        )
    assert spawn.call_args.kwargs.get("stdin") == subprocess.DEVNULL


@pytest.mark.unit
def test_provenance_probe_does_not_inherit_mcp_stdin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Git fallback must leave the server's protocol pipe alone."""
    from src.sim_run.worker import get_repo_sha

    monkeypatch.delenv("GITHUB_SHA", raising=False)
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    with patch("src.sim_run.worker.subprocess.run") as probe:
        probe.return_value.returncode = 1
        get_repo_sha()
    assert probe.call_args.kwargs.get("stdin") == subprocess.DEVNULL
