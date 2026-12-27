"""Isolated subprocess worker pool and process lifecycle management (Epic #14085 / #14088).

Executes simulation runs outside the event loop in isolated worker subprocesses
with configurable wall-clock timeouts, concurrency bounds, Linux rlimits, and
guaranteed process reaping before cleanup.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
from typing import Any

import numpy as np

from src.api.models.requests import MAX_SIMULATION_STEPS
from src.api.models.responses import SimulationErrorInfo
from src.shared.python.core.error_utils import SimulationBusyError
from src.sim_run.models import (
    Provenance,
    ResultEnvelope,
    RunRecord,
    RunRequest,
    SCHEMA_VERSION_V1,
)
from src.sim_run.store import SimulationRunStore
from src.sim_run.validation import validate_result

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# In-repository engines have no separate distribution; the runtime is the app.
_IN_REPO_ENGINES = frozenset({"pendulum", "golf_swing_pendulum", "putting_green"})
_ENGINE_DISTRIBUTIONS: dict[str, tuple[str, ...]] = {
    "drake": ("drake",),
    "pinocchio": ("pin", "pinocchio"),
    "opensim": ("opensim",),
    "myosim": ("myosuite",),
    "jaxsim": ("jaxsim",),
    "mujoco": ("mujoco",),
}
_DEFAULT_TIMESTEP = 0.001
_MAX_PROBE_STEPS = 10
_RESPONSE_TOLERANCE = 1e-9


class WorkerEngineError(RuntimeError):
    """Base error for a worker that cannot produce an honest simulation result."""


class UnsupportedEngineError(WorkerEngineError):
    """The requested engine has no usable runtime in this worker."""


class EngineExecutionError(WorkerEngineError):
    """The engine ran but did not produce a trustworthy result."""


class ControlUnresponsiveError(EngineExecutionError):
    """Control input did not change the trajectory, so the run is not a simulation."""


@dataclass(frozen=True)
class LinuxLimits:
    """Linux process resource limits (verified only on Linux)."""

    cpu_seconds: int | None = None
    memory_bytes: int | None = None


def apply_linux_rlimits(limits: LinuxLimits | None = None) -> bool:
    """Apply Linux POSIX resource limits (RLIMIT_CPU, RLIMIT_AS). Documented verified only on Linux."""
    if limits is None or not sys.platform.startswith("linux"):
        return False
    try:
        from importlib import import_module

        resource: Any = import_module("resource")

        c, m = limits.cpu_seconds, limits.memory_bytes
        if c and c > 0:
            resource.setrlimit(resource.RLIMIT_CPU, (c, c))
        if m and m > 0:
            resource.setrlimit(resource.RLIMIT_AS, (m, m))
        return True
    except (OSError, ValueError) as exc:
        logger.warning("Failed to apply Linux rlimits: %s", exc)
        return False


def reap_subprocess(proc: subprocess.Popen[Any], kill_timeout: float = 1.0) -> int:
    """Terminate, kill if unresponsive, and reap worker subprocess."""
    if proc.poll() is not None:
        return proc.returncode
    killpg = getattr(os, "killpg", None)
    for sig in (15, 9):
        try:
            killpg(proc.pid, sig) if killpg else (
                proc.terminate() if sig == 15 else proc.kill()
            )
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=kill_timeout)
            return proc.returncode if proc.returncode is not None else 0
        except (subprocess.TimeoutExpired, OSError):
            continue
    return proc.returncode if proc.returncode is not None else -1


def _make_preexec(limits: LinuxLimits | None) -> Callable[[], None] | None:
    """Build preexec function on POSIX to establish session and apply rlimits."""
    if os.name != "posix":
        return None

    def _preexec() -> None:
        try:
            getattr(os, "setsid", lambda: None)()
        except OSError:
            pass
        if limits is not None:
            apply_linux_rlimits(limits)

    return _preexec


def get_repo_sha(repo_root: Path | None = None) -> str:
    """Retrieve Git commit SHA of the current repository or runner environment."""
    env_sha = os.environ.get("GITHUB_SHA") or os.environ.get("GIT_COMMIT")
    if env_sha and len(env_sha.strip()) == 40:
        return env_sha.strip()
    try:
        root = repo_root or _REPO_ROOT
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0:
            out = res.stdout.strip()
            if len(out) == 40 and all(c in "0123456789abcdefABCDEF" for c in out):
                return out
    except (OSError, subprocess.SubprocessError):
        pass
    return "0" * 40


def _load_engine(engine_type: str) -> Any:
    """Load the real engine runtime for ``engine_type`` or fail closed."""
    from src.shared.python.engine_core.engine_registry import EngineType

    try:
        resolved = EngineType(engine_type)
    except ValueError as exc:
        raise UnsupportedEngineError(
            f"unsupported engine {engine_type!r}: no EngineType is registered"
        ) from exc

    from src.engines.loaders import LOADER_MAP
    from src.shared.python.data_io.common_utils import GolfModelingError

    loader = LOADER_MAP.get(resolved)
    if loader is None:
        raise UnsupportedEngineError(
            f"unsupported engine {engine_type!r}: no loader is registered"
        )
    try:
        return loader(_REPO_ROOT)
    except (GolfModelingError, ImportError, OSError, RuntimeError, ValueError) as exc:
        raise UnsupportedEngineError(
            f"unsupported engine {engine_type!r}: runtime unavailable ({exc})"
        ) from exc


def _runtime_engine_version(engine_type: str) -> str | None:
    """Return the loaded runtime's version, never a hard-coded stub."""
    if engine_type == "mujoco":
        try:
            import mujoco
        except ImportError:
            return None
        return str(getattr(mujoco, "__version__", "")).strip() or None
    if engine_type in _IN_REPO_ENGINES:
        from src.shared.python.version_info import resolve_app_version

        return resolve_app_version().strip() or None
    from importlib import metadata

    for distribution in _ENGINE_DISTRIBUTIONS.get(engine_type, ()):
        try:
            version = metadata.version(distribution).strip()
        except metadata.PackageNotFoundError:
            continue
        if version:
            return version
    return None


def _require_runtime_version(engine_type: str, version: str | None) -> str:
    """Refuse to report success without a version resolved from the runtime."""
    if not version:
        raise EngineExecutionError(
            f"engine {engine_type!r} reports no runtime version; "
            "refusing to stamp a stub"
        )
    return version


def _initial_state(engine: Any, request: RunRequest) -> tuple[np.ndarray, np.ndarray]:
    """Return the engine's state with any requested initial state overlaid."""
    q_raw, v_raw = engine.get_state()
    q = np.asarray(q_raw, dtype=float)
    v = np.asarray(v_raw, dtype=float)
    requested = request.initial_state or {}
    for key in ("q", "positions"):
        if key in requested:
            q = np.asarray(requested[key], dtype=float)
            break
    for key in ("v", "velocities", "qd"):
        if key in requested:
            v = np.asarray(requested[key], dtype=float)
            break
    if q.shape != np.shape(q_raw) or v.shape != np.shape(v_raw):
        raise EngineExecutionError(
            "initial_state must match the engine state shapes "
            f"{np.shape(q_raw)} and {np.shape(v_raw)}"
        )
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(v))):
        raise EngineExecutionError("initial_state must contain only finite values")
    return q, v


def _control_from_entry(entry: Any) -> np.ndarray:
    """Parse one control entry using the suite's torques/control/u convention."""
    if isinstance(entry, dict):
        for key in ("torques", "control", "u"):
            if key in entry:
                return np.asarray(entry[key], dtype=float)
    elif isinstance(entry, (list, tuple, np.ndarray)):
        return np.asarray(entry, dtype=float)
    raise ValueError(f"control entry has no torques/control/u vector: {entry!r}")


def _control_sequence(
    control_inputs: list[dict[str, Any]] | None, steps: int
) -> list[np.ndarray | None] | None:
    """Expand control entries to one per step, holding the last value."""
    if not control_inputs:
        return None
    sequence: list[np.ndarray | None] = []
    held: np.ndarray | None = None
    for index in range(steps):
        if index < len(control_inputs):
            held = _control_from_entry(control_inputs[index])
        sequence.append(held)
    return sequence


def _probe_sizes(engine: Any, nv: int) -> list[int]:
    """Candidate control dimensions, most specific first."""
    sizes: list[int] = []
    sources = (
        getattr(getattr(engine, "model", None), "nu", None),
        getattr(engine, "nu", None),
        getattr(engine, "n_u", None),
        nv,
        1,
    )
    for source in sources:
        if (
            isinstance(source, (int, np.integer))
            and int(source) > 0
            and int(source) not in sizes
        ):
            sizes.append(int(source))
    return sizes


def _zero_control(engine: Any, nv: int) -> None:
    """Zero the engine control when the engine exposes a matching input."""
    for size in _probe_sizes(engine, nv):
        try:
            engine.set_control(np.zeros(size))
            return
        except (TypeError, ValueError):
            continue


def _rollout(
    engine: Any,
    q0: np.ndarray,
    v0: np.ndarray,
    steps: int,
    dt: float,
    controls: list[np.ndarray | None] | None,
) -> list[list[float]]:
    """Step the engine from ``(q0, v0)`` and record every state as ``[t, q..., v...]``."""
    engine.reset()
    engine.set_state(q0, v0)
    if controls is None:
        _zero_control(engine, len(v0))
    rows = [[engine.get_time(), *q0.tolist(), *v0.tolist()]]
    for index in range(steps):
        control = controls[index] if controls is not None else None
        if control is not None:
            engine.set_control(control)
        engine.step(dt)
        q, v = engine.get_state()
        rows.append(
            [
                engine.get_time(),
                *np.asarray(q, dtype=float).tolist(),
                *np.asarray(v, dtype=float).tolist(),
            ]
        )
    return rows


def _require_real_step(engine_type: str, rows: list[list[float]], steps: int) -> None:
    """Refuse a result whose engine never advanced time or produced non-finite state."""
    if steps < 1 or len(rows) != steps + 1:
        raise EngineExecutionError(
            f"engine {engine_type!r} executed {len(rows) - 1} of {steps} steps"
        )
    if len({len(row) for row in rows}) != 1:
        raise EngineExecutionError(
            f"engine {engine_type!r} produced inconsistent state shapes"
        )
    if float(rows[-1][0]) - float(rows[0][0]) <= 0.0:
        raise EngineExecutionError(
            f"engine {engine_type!r} did not advance simulation time for any step"
        )
    states = np.asarray([row[1:] for row in rows], dtype=float)
    if not np.all(np.isfinite(states)):
        raise EngineExecutionError(
            f"engine {engine_type!r} produced non-finite trajectory state"
        )


def _rows_differ(left: list[list[float]], right: list[list[float]]) -> bool:
    """Compare two trajectories on state only (the time column is not response)."""
    if len(left) != len(right):
        return True
    left_states = np.asarray([row[1:] for row in left], dtype=float)
    right_states = np.asarray([row[1:] for row in right], dtype=float)
    if left_states.shape != right_states.shape:
        return True
    return bool(np.max(np.abs(left_states - right_states)) > _RESPONSE_TOLERANCE)


def _probe_control_response(
    engine: Any, q0: np.ndarray, v0: np.ndarray, steps: int, dt: float
) -> tuple[list[list[float]], list[list[float]] | None]:
    """Return the zero-control baseline and the first control-driven trajectory that differs."""
    probe_steps = min(steps, _MAX_PROBE_STEPS)
    baseline = _rollout(engine, q0, v0, probe_steps, dt, None)
    for size in _probe_sizes(engine, len(v0)):
        probe: list[np.ndarray | None] = [np.ones(size)] * probe_steps
        try:
            probe_rows = _rollout(engine, q0, v0, probe_steps, dt, probe)
        except (TypeError, ValueError):
            continue
        if _rows_differ(probe_rows, baseline):
            return baseline, probe_rows
    return baseline, None


def _require_control_response(
    engine_type: str,
    baseline: list[list[float]],
    controlled: list[list[float]] | None,
) -> None:
    """Refuse success unless control input demonstrably changes the trajectory."""
    if controlled is None or not _rows_differ(controlled, baseline):
        raise ControlUnresponsiveError(
            f"engine {engine_type!r} trajectory does not respond to control input"
        )


def run_simulation_job(request: RunRequest, run_id: str) -> ResultEnvelope:
    """Run one real engine rollout and return an honest ResultEnvelope.

    Raises:
        UnsupportedEngineError: when the engine has no usable runtime.
        EngineExecutionError: when no real step or runtime version could be shown.
        ControlUnresponsiveError: when control input does not change the trajectory.
    """
    engine_type = str(request.engine_type)
    engine = _load_engine(engine_type)
    engine_version = _require_runtime_version(
        engine_type, _runtime_engine_version(engine_type)
    )
    dt = float(request.timestep) if request.timestep is not None else _DEFAULT_TIMESTEP
    steps = max(1, round(float(request.duration) / dt))
    if steps > MAX_SIMULATION_STEPS:
        raise EngineExecutionError(
            f"{steps} steps exceed the {MAX_SIMULATION_STEPS} step bound; "
            "use a larger timestep"
        )
    try:
        if request.model_path:
            engine.load_from_path(str(request.model_path))
        engine.reset()
        q0, v0 = _initial_state(engine, request)
        controls = _control_sequence(request.control_inputs, steps)
        rows = _rollout(engine, q0, v0, steps, dt, controls)
        _require_real_step(engine_type, rows, steps)
        baseline, controlled = _probe_control_response(engine, q0, v0, steps, dt)
        _require_control_response(engine_type, baseline, controlled)
        if controls is not None:
            probe_steps = min(steps, _MAX_PROBE_STEPS)
            has_requested = any(
                control is not None and bool(np.any(control))
                for control in controls[:probe_steps]
            )
            if has_requested and not _rows_differ(rows[: probe_steps + 1], baseline):
                raise ControlUnresponsiveError(
                    f"engine {engine_type!r} trajectory does not respond to control input"
                )
    except WorkerEngineError:
        raise
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise EngineExecutionError(f"engine {engine_type!r} failed: {exc}") from exc

    now = datetime.now(timezone.utc).isoformat()
    return ResultEnvelope(
        schema_version=SCHEMA_VERSION_V1,
        run_id=run_id,
        provenance=Provenance(
            repo_sha=get_repo_sha(),
            engine_type=engine_type,
            engine_version=engine_version,
            input_sha256=hashlib.sha256(
                request.model_dump_json().encode("utf-8")
            ).hexdigest(),
            created_at=now,
            completed_at=now,
            host=platform.node(),
        ),
        validation_status="unvalidated",
        validation_errors=[],
        success=True,
        data={
            "duration": request.duration,
            "timestep": dt,
            "steps": steps,
            "engine": engine_type,
            "engine_version": engine_version,
            "trajectory": rows,
        },
        analysis_results=None,
        artifacts=[],
        error=None,
    )


class SimulationWorkerPool:
    """Bounded subprocess worker pool for isolated simulation runs."""

    def __init__(
        self,
        store: SimulationRunStore,
        *,
        max_concurrency: int = 2,
        default_timeout_seconds: float = 300.0,
        limits: LinuxLimits | None = None,
        python_executable: str = sys.executable,
        repo_root: Path | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        self.store = store
        self.max_concurrency = max_concurrency
        self.default_timeout_seconds = default_timeout_seconds
        self.limits = limits
        self.python_executable = python_executable
        self.repo_root = repo_root or _REPO_ROOT
        self._semaphore = threading.BoundedSemaphore(max_concurrency)

    def _build_cmd(
        self, run_id: str, record: RunRecord, worker_cmd: list[str] | None
    ) -> tuple[list[str], Path]:
        run_dir = self.store.get_run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        inp, out = run_dir / "input.json", run_dir / "output.json"
        inp.write_text(record.request.model_dump_json(indent=2), encoding="utf-8")
        if worker_cmd:
            return list(worker_cmd), out
        return [
            self.python_executable,
            "-m",
            "src.sim_run.worker",
            "--input",
            str(inp),
            "--output",
            str(out),
            "--run-id",
            run_id,
        ], out

    def _resolve_record(
        self,
        run_id: str,
        proc: subprocess.Popen[Any],
        out: Path,
        timed_out: bool,
        timeout: float,
        stderr: str,
    ) -> RunRecord:
        def _fail(
            code: str, msg: str, details: dict[str, Any] | None = None
        ) -> RunRecord:
            err = SimulationErrorInfo(
                code=code, stage="execution", message=msg, details=details
            )
            return self.store.transition(run_id, "failed", error=err)

        if timed_out:
            return _fail(
                "timeout",
                f"Simulation run '{run_id}' exceeded wall-clock timeout of {timeout}s",
                {"timeout_seconds": timeout, "exit_code": proc.returncode},
            )
        if proc.returncode != 0:
            return _fail(
                "worker_error",
                f"Worker process exited with code {proc.returncode}",
                {"exit_code": proc.returncode, "stderr": (stderr or "")[:1000]},
            )
        if not out.is_file():
            return _fail(
                "missing_output",
                "Worker process finished without writing output envelope",
            )
        try:
            raw_data = json.loads(out.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            return _fail(
                "invalid_result_envelope",
                f"Failed to parse result envelope: {exc}",
            )

        is_valid, envelope, val_errors = validate_result(raw_data)
        if not is_valid:
            diag = "; ".join(val_errors)
            err = SimulationErrorInfo(
                code="validation_failed",
                stage="validation",
                message=f"Simulation run '{run_id}' failed result validation: {diag}",
                details={"validation_errors": val_errors},
            )
            return self.store.transition(run_id, "failed", result=envelope, error=err)

        if envelope is None or not envelope.success:
            failure_err = envelope.error if envelope else None
            return self.store.transition(
                run_id, "failed", result=envelope, error=failure_err
            )

        return self.store.transition(run_id, "succeeded", result=envelope)

    def execute_run(
        self,
        run: str | RunRecord,
        *,
        worker_cmd: list[str] | None = None,
        timeout_seconds: float | None = None,
        on_cleanup: Callable[[], None] | None = None,
        block: bool = True,
        wait_timeout: float | None = None,
    ) -> RunRecord:
        """Execute a simulation run in an isolated worker subprocess."""
        if not self._semaphore.acquire(blocking=block, timeout=wait_timeout):
            raise SimulationBusyError(
                f"Concurrency limit ({self.max_concurrency}) reached"
            )

        try:
            record = self.store.get_run(run) if isinstance(run, str) else run
            run_id = record.run_id
            self.store.transition(run_id, "running")
            timeout = (
                timeout_seconds
                or record.request.timeout_seconds
                or self.default_timeout_seconds
            )
            cmd, out = self._build_cmd(run_id, record, worker_cmd)

            env = dict(os.environ)
            pypath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{self.repo_root}{os.pathsep}{pypath}"
                if pypath
                else str(self.repo_root)
            )

            proc = subprocess.Popen(
                cmd,
                # The MCP host owns stdin. Workers receive their request by file.
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(self.repo_root),
                env=env,
                preexec_fn=_make_preexec(self.limits),
            )

            timed_out, stdout, stderr = False, "", ""
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                reap_subprocess(proc)
                if on_cleanup:
                    on_cleanup()

            return self._resolve_record(run_id, proc, out, timed_out, timeout, stderr)
        finally:
            self._semaphore.release()


def main() -> int:
    """CLI entrypoint for standalone worker subprocess; nonzero means no result."""
    p = argparse.ArgumentParser(description="Simulation worker subprocess")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--run-id", required=False)
    args = p.parse_args()
    req = RunRequest.model_validate(
        json.loads(Path(args.input).read_text(encoding="utf-8"))
    )
    rid = args.run_id or f"run_{hashlib.sha256(os.urandom(16)).hexdigest()[:16]}"
    try:
        res = run_simulation_job(req, run_id=rid)
    except WorkerEngineError as exc:
        sys.stderr.write(f"ud-sim worker error: {exc}\n")
        return 1
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
