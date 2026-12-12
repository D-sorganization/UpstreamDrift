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
    """Direct execution produces a real trajectory, runtime version, and success."""
    envelope = run_simulation_job(sample_request, run_id="run_direct_123")
    assert envelope.run_id == "run_direct_123" and envelope.success is True
    assert envelope.provenance.input_sha256 is not None
    assert envelope.provenance.engine_version
    assert envelope.provenance.engine_version != "1.0.0"
    assert len(envelope.data["trajectory"]) == 101


class _FakeEngine:
    """Minimal engine stand-in to falsify each worker honesty check."""

    def __init__(
        self,
        *,
        advance_time: bool = True,
        respond_to_control: bool = True,
        nu: int = 2,
    ) -> None:
        self.nu = nu
        self.model = None
        self._advance_time = advance_time
        self._respond_to_control = respond_to_control
        self.time = 0.0
        self.q = np.zeros(2)
        self.v = np.zeros(2)
        self.control = np.zeros(nu)

    def reset(self) -> None:
        self.time = 0.0
        self.q = np.zeros(2)
        self.v = np.zeros(2)
        self.control = np.zeros(self.nu)

    def set_state(self, q: np.ndarray, v: np.ndarray) -> None:
        self.q = np.asarray(q, dtype=float).copy()
        self.v = np.asarray(v, dtype=float).copy()

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.q.copy(), self.v.copy()

    def set_control(self, u: np.ndarray) -> None:
        u_arr = np.asarray(u, dtype=float)
        if len(u_arr) != self.nu:
            raise ValueError(f"control size mismatch: {len(u_arr)} != {self.nu}")
        self.control = u_arr.copy()

    def step(self, dt: float | None = None) -> None:
        step = 0.01 if dt is None else float(dt)
        if self._advance_time:
            self.time += step
        if self._respond_to_control:
            self.v = self.v + self.control * step
        self.q = self.q + self.v * step

    def get_time(self) -> float:
        return self.time


@pytest.mark.unit
def test_unsupported_engine_raises_instead_of_stamping_valid() -> None:
    """An engine with no runtime must fail loud, not emit a success envelope."""
    request = RunRequest(engine_type="myosuite", duration=0.1, timestep=0.01)
    with pytest.raises(UnsupportedEngineError, match="myosuite"):
        run_simulation_job(request, run_id="run_unsupported")


@pytest.mark.unit
def test_worker_pool_marks_unsupported_engine_failed(
    run_store: SimulationRunStore,
) -> None:
    """The subprocess exits nonzero for an unsupported engine, so the run fails."""
    request = RunRequest(engine_type="myosuite", duration=0.1, timestep=0.01)
    record = run_store.create_run(request)
    finished = SimulationWorkerPool(run_store, max_concurrency=1).execute_run(
        record.run_id
    )
    assert finished.status == "failed"
    assert finished.error is not None and finished.error.code == "worker_error"
    assert finished.result is None


@pytest.mark.unit
def test_run_simulation_job_requires_a_real_engine_step(monkeypatch: Any) -> None:
    """A step that never advances time is not a real engine step."""
    monkeypatch.setattr(
        "src.sim_run.worker._load_engine",
        lambda engine_type: _FakeEngine(advance_time=False),
    )
    request = RunRequest(engine_type="pendulum", duration=0.1, timestep=0.01)
    with pytest.raises(EngineExecutionError, match="step"):
        run_simulation_job(request, run_id="run_no_step")


@pytest.mark.unit
def test_run_simulation_job_requires_runtime_engine_version(monkeypatch: Any) -> None:
    """Success is refused when the runtime engine version cannot be resolved."""
    monkeypatch.setattr(
        "src.sim_run.worker._load_engine", lambda engine_type: _FakeEngine()
    )
    monkeypatch.setattr(
        "src.sim_run.worker._runtime_engine_version", lambda engine_type: None
    )
    request = RunRequest(engine_type="pendulum", duration=0.1, timestep=0.01)
    with pytest.raises(EngineExecutionError, match="version"):
        run_simulation_job(request, run_id="run_no_version")


@pytest.mark.unit
def test_run_simulation_job_requires_control_responsive_trajectory(
    monkeypatch: Any,
) -> None:
    """Success is refused when control input does not change the trajectory."""
    monkeypatch.setattr(
        "src.sim_run.worker._load_engine",
        lambda engine_type: _FakeEngine(respond_to_control=False),
    )
    monkeypatch.setattr(
        "src.sim_run.worker._runtime_engine_version", lambda engine_type: "9.9.9"
    )
    request = RunRequest(engine_type="pendulum", duration=0.1, timestep=0.01)
    with pytest.raises(ControlUnresponsiveError):
        run_simulation_job(request, run_id="run_unresponsive")


@pytest.mark.unit
def test_run_simulation_job_records_real_trajectory(monkeypatch: Any) -> None:
    """A responsive engine yields the runtime version and every stepped state."""
    monkeypatch.setattr(
        "src.sim_run.worker._load_engine", lambda engine_type: _FakeEngine()
    )
    monkeypatch.setattr(
        "src.sim_run.worker._runtime_engine_version", lambda engine_type: "9.9.9"
    )
    request = RunRequest(engine_type="pendulum", duration=0.1, timestep=0.01)
    envelope = run_simulation_job(request, run_id="run_real")

    assert envelope.success is True
    assert envelope.provenance.engine_version == "9.9.9"
    rows = envelope.data["trajectory"]
    assert len(rows) == 11
    assert rows[-1][0] > rows[0][0]
    assert envelope.validation_status == "unvalidated"
