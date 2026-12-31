"""Training scheduler — admission, lifecycle, and observer surface.

The scheduler is the single object the GUI (PR3) and CLI / API layers
interact with for everything training-related. It owns:

- The :class:`JobRegistry` (what jobs exist, in what status).
- A :class:`RunnerRegistry` (which framework adapters are available).
- A :class:`Driver` (how jobs actually run — in-process by default).
- An optional :class:`CompatibilityChecker` (idiot-proof engine gate).
- A list of observers (functions called whenever a job's status
  changes — the dashboard subscribes to this).

The scheduler does *no* training itself; it choreographs registry
updates and driver calls. Every state transition goes through
:meth:`TrainingJob.with_status`, so the state machine is the single
source of truth for what's legal.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .compatibility import CompatibilityChecker, CompatibilityReport
from .config import TrainingConfig
from .contracts import ProgressSink
from .errors import CompatibilityError, JobNotFoundError, TrainingError
from .identifiers import JobId, new_job_id, new_run_id
from .job import RunResult, TrainingJob
from .registry import JobFilter, JobRegistry
from .runtime.driver import Driver, DriverError, JobHandle, JobHandleStatus
from .runtime.progress_sinks import NullProgressSink
from .runtime.runner_registry import RunnerRegistry
from .status import TrainingStatus

__all__ = [
    "DynamicsBaselineBudget",
    "MaskedProposalBudget",
    "neural_masked_proposal_budget",
    "Scheduler",
    "SchedulerError",
    "StatusChangeEvent",
    "TeacherCorpusBudget",
    "neural_dynamics_baseline_budget",
    "neural_teacher_corpus_budget",
]


logger = logging.getLogger(__name__)


class SchedulerError(TrainingError):
    """Raised when the scheduler cannot satisfy a request.

    Sub-cases (compatibility, missing runner, missing job) raise their
    own dedicated exception types from :mod:`errors` /
    :mod:`runtime.runner_registry`; this is the catch-all for cases
    the scheduler itself decides about (e.g. illegal cancel-of-cancel).
    """


@dataclass(frozen=True, slots=True)
class StatusChangeEvent:
    """Observation passed to every registered status-change observer."""

    job: TrainingJob
    previous_status: TrainingStatus
    new_status: TrainingStatus
    timestamp: float


@dataclass(frozen=True, slots=True)
class TeacherCorpusBudget:
    """Admission budget for NM-04 nested teacher-corpus jobs (#10619).

    Attributes:
        stages: Nested episode caps from NM-01 ``NESTED_EPISODE_STAGES``.
        teacher_schema: Wire id for teacher episode records.
        acquisition_schema: Wire id for active-learning acquisition logs.
    """

    stages: tuple[int, ...]
    teacher_schema: str
    acquisition_schema: str

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("stages must be non-empty")
        if any(size < 1 for size in self.stages):
            raise ValueError("each stage size must be >= 1")
        if not self.teacher_schema.strip():
            raise ValueError("teacher_schema must be non-empty")
        if not self.acquisition_schema.strip():
            raise ValueError("acquisition_schema must be non-empty")


def neural_teacher_corpus_budget() -> TeacherCorpusBudget:
    """Return frozen NM-01 stage sizes + NM-04 schema ids for job admission.

    Design by Contract:
    - Stage sizes come from ``NESTED_EPISODE_STAGES`` (NM-01), never invented
      in the training package.
    - Schema strings match ``neural_motion.teachers`` public constants.
    - Lazy imports keep the scheduler importable without neural extras.

    This is the training-scheduler reuse seam for #10619: teacher-generation
    jobs admit against the same nested caps as the benefit experiment.
    """

    from src.shared.python.neural_motion.experiment import NESTED_EPISODE_STAGES
    from src.shared.python.neural_motion.teachers import (
        ACQUISITION_SCHEMA,
        TEACHER_SCHEMA,
    )

    return TeacherCorpusBudget(
        stages=NESTED_EPISODE_STAGES,
        teacher_schema=TEACHER_SCHEMA,
        acquisition_schema=ACQUISITION_SCHEMA,
    )


@dataclass(frozen=True, slots=True)
class DynamicsBaselineBudget:
    """Admission budget for NM-05 classical/neural dynamics pilots (#10620).

    Attributes:
        schema: Wire id for dynamics-baseline receipts.
        seeds: Frozen three-seed schedule from NM-01 benefit experiment.
        tasks: Forward acceleration, next-state and inverse-control tasks.
    """

    schema: str
    seeds: tuple[int, ...]
    tasks: tuple[object, ...]

    def __post_init__(self) -> None:
        if not self.schema.strip():
            raise ValueError("schema must be non-empty")
        if len(self.seeds) != 3:
            raise ValueError("seeds must be the frozen three-seed schedule")
        if not self.tasks:
            raise ValueError("tasks must be non-empty")


def neural_dynamics_baseline_budget() -> DynamicsBaselineBudget:
    """Return frozen NM-05 schema, seeds and task kinds for job admission.

    Design by Contract:
    - Seeds come from NM-01 ``DEFAULT_TRAINING_SEEDS`` via the benefit
      experiment freeze (three seeds); never invented here.
    - Schema and task enums come from ``neural_motion.baselines``.
    - Lazy imports keep the scheduler importable without neural extras.

    This is the training-scheduler reuse seam for #10620. Framework runners
    remain in :mod:`runtime.runner_registry`; the pilot trainer is separate.
    """

    from src.shared.python.neural_motion.baselines import (
        BASELINE_SCHEMA,
        DynamicsTaskKind,
    )
    from src.shared.python.neural_motion.experiment import DEFAULT_TRAINING_SEEDS

    return DynamicsBaselineBudget(
        schema=BASELINE_SCHEMA,
        seeds=DEFAULT_TRAINING_SEEDS,
        tasks=(
            DynamicsTaskKind.FORWARD_ACCELERATION,
            DynamicsTaskKind.FORWARD_NEXT_STATE,
            DynamicsTaskKind.INVERSE_CONTROL,
        ),
    )


@dataclass(frozen=True, slots=True)
class MaskedProposalBudget:
    """Frozen NM-06 admission budget for masked proposal pilots.

    Attributes:
        schema: ``neural-masked-proposals/1.0.0``.
        seeds: Frozen three-seed schedule from NM-01.
        modes: Selected-teacher plus mixture ablation labels.
    """

    schema: str
    seeds: tuple[int, ...]
    modes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.schema.strip():
            raise ValueError("schema must be non-empty")
        if len(self.seeds) != 3:
            raise ValueError("seeds must be the frozen three-seed schedule")
        if not self.modes:
            raise ValueError("modes must be non-empty")


def neural_masked_proposal_budget() -> MaskedProposalBudget:
    """Return frozen NM-06 schema, seeds and mode labels for job admission.

    Design by Contract:
    - Seeds come from NM-01 ``DEFAULT_TRAINING_SEEDS`` (three seeds).
    - Schema matches proposal checkpoint / training payload version.
    - Lazy imports keep the scheduler importable without torch.

    Training-scheduler reuse seam for #10621. Does not invent native
    training success or acceleration claims.
    """

    from src.shared.python.neural_motion.experiment import DEFAULT_TRAINING_SEEDS

    return MaskedProposalBudget(
        schema="neural-masked-proposals/1.0.0",
        seeds=DEFAULT_TRAINING_SEEDS,
        modes=("selected", "mixture"),
    )


StatusObserver = Callable[[StatusChangeEvent], None]
"""Type of callbacks registered with :meth:`Scheduler.on_status_change`."""

ProgressSinkFactory = Callable[[TrainingJob], ProgressSink]
"""Per-job sink factory; the scheduler invokes it when starting a job."""


_RUNNING_HANDLES_LOCK_NAME = "scheduler"


class Scheduler:
    """Coordinates training-job admission, lifecycle, and observation.

    Args:
        registry: Job registry the scheduler owns. Each scheduler
            should have its own registry; sharing across schedulers is
            not supported.
        runners: Lookup for per-framework adapters.
        driver: Execution backend. Defaults to in-process; subprocess
            and ray backends slot in here.
        compatibility_checker: Optional engine-compat gate. When
            provided, :meth:`submit` calls
            :meth:`CompatibilityChecker.check` against the configured
            target engine before transitioning to ``QUEUED``.
        progress_sink_factory: Builds the :class:`ProgressSink` for
            each job. Defaults to a factory that returns a shared
            :class:`NullProgressSink`. PR3 wires the dashboard's
            realtime channel sink here.
        clock: Function returning current wall-clock time (seconds).
            Defaulted to :func:`time.time` so tests can inject a
            deterministic clock.
    """

    __slots__ = (
        "_clock",
        "_compat",
        "_driver",
        "_handles",
        "_lock",
        "_observers",
        "_progress_factory",
        "_registry",
        "_runners",
        "_starting",
    )

    def __init__(
        self,
        *,
        registry: JobRegistry,
        runners: RunnerRegistry,
        driver: Driver,
        compatibility_checker: CompatibilityChecker | None = None,
        progress_sink_factory: ProgressSinkFactory | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(registry, JobRegistry):
            raise TypeError("registry must be a JobRegistry")
        if not isinstance(runners, RunnerRegistry):
            raise TypeError("runners must be a RunnerRegistry")
        if not isinstance(driver, Driver):
            raise TypeError("driver must satisfy the Driver Protocol")
        if compatibility_checker is not None and not isinstance(
            compatibility_checker, CompatibilityChecker
        ):
            raise TypeError(
                "compatibility_checker must be a CompatibilityChecker or None"
            )
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._registry = registry
        self._runners = runners
        self._driver = driver
        self._compat = compatibility_checker
        self._progress_factory = progress_sink_factory or (
            lambda _job: NullProgressSink()
        )
        self._clock = clock
        self._observers: list[StatusObserver] = []
        self._handles: dict[JobId, JobHandle] = {}
        self._starting: set[JobId] = set()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ submit

    def submit(
        self,
        config: TrainingConfig,
        *,
        target_engine: str | None = None,
        job_id: JobId | None = None,
    ) -> TrainingJob:
        """Validate, register, and queue a training job.

        Args:
            config: The validated configuration.
            target_engine: Optional engine name. When provided AND a
                ``compatibility_checker`` is configured, the
                checker runs first and an incompatible pairing raises
                :class:`CompatibilityError` *before* anything is
                registered.
            job_id: Optional explicit id (for retries / re-submits).
                Defaults to a fresh UUID4-hex id.

        Returns:
            The newly-registered job in :attr:`TrainingStatus.QUEUED`.

        Raises:
            CompatibilityError: When the compatibility check fails.
            NoRunnerAvailableError: When no runner is registered for
                the config's framework.
        """

        if not isinstance(config, TrainingConfig):
            raise TypeError(f"expected TrainingConfig (got {type(config).__name__})")
        if target_engine is not None and self._compat is not None:
            report = self._compat.check(config, target_engine)
            if not report.is_compatible:
                raise self._compat_error(report, target_engine)
        # Fail fast if no runner is registered, so users see the
        # mistake at submit time, not minutes later when the driver
        # tries to start the job.
        self._runners.resolve(config)
        identifier = job_id if job_id is not None else new_job_id()
        now = self._clock()
        pending = TrainingJob(
            job_id=identifier,
            config=config,
            status=TrainingStatus.PENDING,
            created_at=now,
        )
        self._registry.add(pending)
        queued = pending.with_status(TrainingStatus.QUEUED, now=now)
        self._registry.replace(queued)
        self._notify(pending, queued, now)
        return queued

    @staticmethod
    def _compat_error(report: CompatibilityReport, engine: str) -> CompatibilityError:
        msgs = "; ".join(i.message for i in report.errors)
        return CompatibilityError(
            f"engine {engine!r} is incompatible with the submitted config: {msgs}"
        )

    # ------------------------------------------------------------------ start

    def start(self, job_id: JobId) -> TrainingJob:
        """Start a queued job, preserving any cancellation during driver startup.

        Admission, handle publication and registry transitions share the lifecycle
        lock. Driver startup runs outside it, so cancel need not wait for startup.
        A cancellation accepted in that window cancels the handle on publication.
        """

        with self._lock:
            job = self._registry.get(job_id)
            if job.status is not TrainingStatus.QUEUED or job_id in self._starting:
                raise SchedulerError(
                    f"cannot start job {job_id.value!r} in status {job.status.value!r}"
                )
            self._starting.add(job_id)
        try:
            now = self._clock()
            run_id = new_run_id()
            job_with_run = TrainingJob(
                job_id=job.job_id,
                config=job.config,
                status=job.status,
                created_at=job.created_at,
                started_at=job.started_at,
                completed_at=job.completed_at,
                error_message=job.error_message,
                run_id=run_id,
            )
            progress = self._progress_factory(job_with_run)
            # Driver startup may block. Keep cancellation responsive while it runs.
            handle = self._driver.start(job_with_run, progress=progress)
            with self._lock:
                self._handles[job_id] = handle
                current = self._registry.get(job_id)
                if current.status is TrainingStatus.CANCELLED:
                    # Cancellation won before publication: stop the actual token,
                    # retain its terminal status, and leave the handle collectable.
                    self._driver.cancel(handle)
                    return current
                running = job_with_run.with_status(TrainingStatus.RUNNING, now=now)
                self._registry.replace(running)
            self._notify(job, running, now)
            return running
        finally:
            with self._lock:
                self._starting.discard(job_id)

    # ------------------------------------------------------------------ cancel

    def cancel(self, job_id: JobId) -> TrainingJob:
        """Signal cancellation. The runner observes via the cancel token.

        Transitions the registry entry to ``CANCELLED`` immediately so
        the dashboard updates without waiting for the runner to wind
        down. The driver still observes the cancel token and returns
        a terminal :class:`RunResult` asynchronously; :meth:`collect`
        reconciles the two once the run is finished.
        """

        with self._lock:
            job = self._registry.get(job_id)
            if job.status.is_terminal:
                raise SchedulerError(
                    f"cannot cancel job {job_id.value!r} in terminal status "
                    f"{job.status.value!r}"
                )
            handle = self._handles.get(job_id)
            if handle is not None:
                self._driver.cancel(handle)
            now = self._clock()
            cancelled = job.with_status(TrainingStatus.CANCELLED, now=now)
            self._registry.replace(cancelled)
        self._notify(job, cancelled, now)
        return cancelled

    # ------------------------------------------------------------------ pause / resume

    def pause(self, job_id: JobId) -> TrainingJob:
        """Mark a ``RUNNING`` job as ``PAUSED``.

        Note: this is a *registry-level* pause — the underlying runner
        does not necessarily halt. PR5 introduces a richer cooperative
        pause via a ``PauseToken``; for now this is the lightweight
        intent marker the dashboard reads.
        """

        with self._lock:
            job = self._registry.get(job_id)
            if job.status is not TrainingStatus.RUNNING:
                raise SchedulerError(
                    f"can only pause RUNNING jobs (got {job.status.value!r})"
                )
            now = self._clock()
            paused = job.with_status(TrainingStatus.PAUSED, now=now)
            self._registry.replace(paused)
        self._notify(job, paused, now)
        return paused

    def resume(self, job_id: JobId) -> TrainingJob:
        """Transition a ``PAUSED`` job back to ``RUNNING``."""

        with self._lock:
            job = self._registry.get(job_id)
            if job.status is not TrainingStatus.PAUSED:
                raise SchedulerError(
                    f"can only resume PAUSED jobs (got {job.status.value!r})"
                )
            now = self._clock()
            running = job.with_status(TrainingStatus.RUNNING, now=now)
            self._registry.replace(running)
        self._notify(job, running, now)
        return running

    # ------------------------------------------------------------------ fail

    def fail(self, job_id: JobId, error_message: str) -> TrainingJob:
        """Transition a non-terminal job to ``FAILED`` with ``error_message``.

        If the job is already in a terminal status (``COMPLETED``, ``FAILED``,
        or ``CANCELLED``), the existing record is returned unchanged.

        Args:
            job_id: Identifier of the job to mark failed.
            error_message: Non-empty description of the failure cause.

        Returns:
            The updated ``FAILED`` job, or the existing terminal job.

        Raises:
            ValueError: If ``error_message`` is not a non-empty string.
        """

        if not isinstance(error_message, str) or not error_message.strip():
            raise ValueError("error_message must be a non-empty string")
        with self._lock:
            job = self._registry.get(job_id)
            if job.status.is_terminal:
                return job
            now = self._clock()
            target = job
            if target.status is TrainingStatus.PENDING:
                target = target.with_status(TrainingStatus.QUEUED, now=now)
            if target.started_at is None:
                run_id = target.run_id if target.run_id is not None else new_run_id()
                target = target.with_status(
                    TrainingStatus.RUNNING, now=now, run_id=run_id
                )
            failed = target.with_status(
                TrainingStatus.FAILED,
                now=now,
                error_message=error_message,
            )
            self._registry.replace(failed)
        self._notify(job, failed, now)
        return failed

    # ------------------------------------------------------------------ collect

    def collect(self, job_id: JobId, *, timeout: float | None = None) -> RunResult:
        """Block until a job's driver-side run finishes, then reconcile.

        Returns the :class:`RunResult` the driver produced and updates
        the registry to the corresponding terminal status. Safe to
        call after :meth:`cancel`; the result's status will normally
        be ``CANCELLED`` in that case. Unexpected exceptions raised by
        the driver are converted into a ``FAILED`` status update unless
        the call merely timed out while the job is still running.
        """

        with self._lock:
            handle = self._handles.get(job_id)
        if handle is None:
            raise SchedulerError(
                f"no driver handle for job {job_id.value!r} (was it started?)"
            )
        try:
            result = self._driver.result(handle, timeout=timeout)
        except Exception as exc:
            if self._is_timeout_error(handle, exc, timeout=timeout):
                raise
            logger.exception("driver.result raised for job %s", job_id.value)
            failed = self.fail(job_id, self._format_failure(exc))
            return self._result_from_terminal_job(failed)
        with self._lock:
            job = self._registry.get(job_id)
            if job.status.is_terminal:
                # cancel() already updated registry; preserve that.
                return result
            now = self._clock()
            if result.status is TrainingStatus.FAILED:
                updated = job.with_status(
                    TrainingStatus.FAILED,
                    now=now,
                    error_message=result.error or "runner reported failure",
                )
            elif result.status in (TrainingStatus.COMPLETED, TrainingStatus.CANCELLED):
                updated = job.with_status(result.status, now=now)
            else:  # pragma: no cover - driver guarantees terminal
                raise SchedulerError(
                    f"driver returned non-terminal status {result.status.value!r}"
                )
            self._registry.replace(updated)
        self._notify(job, updated, now)
        return result

    def run_job(
        self,
        job_id: JobId,
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> RunResult | None:
        """Run one queued job end-to-end and contain unexpected failures.

        Designed for sequential worker loops: any unexpected exception raised
        during startup, cancellation check, or collection is logged and
        recorded as ``FAILED`` on the job so the worker survives and the queue
        advances to the next job.

        Args:
            job_id: Identifier of the job to run.
            should_cancel: Optional predicate checked after startup to cancel
                the job if shutdown began during startup.

        Returns:
            The terminal :class:`RunResult`, or ``None`` if the job was not
            ``QUEUED`` or is not registered.
        """

        try:
            if self.get(job_id).status is not TrainingStatus.QUEUED:
                return None
            self.start(job_id)
            if should_cancel is not None and should_cancel():
                self._cancel_if_active(job_id)
            return self.collect(job_id)
        except Exception as exc:
            if (
                isinstance(exc, SchedulerError)
                and self.has(job_id)
                and self.get(job_id).status.is_terminal
            ):
                return None
            logger.exception("job %s failed unexpectedly", job_id.value)
            failed = self._record_unexpected_failure(job_id, exc)
            if failed is None:
                return None
            return self._result_from_terminal_job(failed)

    def _is_timeout_error(
        self, handle: JobHandle, exc: Exception, *, timeout: float | None
    ) -> bool:
        if timeout is None or not isinstance(exc, DriverError):
            return False
        try:
            return self._driver.status(handle) is not JobHandleStatus.FINISHED
        except DriverError:
            return False

    @staticmethod
    def _format_failure(exc: BaseException) -> str:
        detail = str(exc).strip()
        return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__

    def _record_unexpected_failure(
        self, job_id: JobId, exc: Exception
    ) -> TrainingJob | None:
        if not self.has(job_id):
            return None
        return self.fail(job_id, self._format_failure(exc))

    @staticmethod
    def _result_from_terminal_job(job: TrainingJob) -> RunResult:
        run_id = job.run_id if job.run_id is not None else new_run_id()
        error = job.error_message if job.status is TrainingStatus.FAILED else None
        return RunResult(
            run_id=run_id,
            status=job.status,
            duration_s=0.0,
            error=error,
        )

    def _cancel_if_active(self, job_id: JobId) -> None:
        try:
            self.cancel(job_id)
        except SchedulerError:
            if not self.get(job_id).status.is_terminal:
                raise

    # ------------------------------------------------------------------ observers

    def on_status_change(self, observer: StatusObserver) -> Callable[[], None]:
        """Register a status-change observer. Returns an unsubscribe fn."""

        if not callable(observer):
            raise TypeError("observer must be callable")
        with self._lock:
            self._observers.append(observer)

        def _unsubscribe() -> None:
            with self._lock:
                try:
                    self._observers.remove(observer)
                except ValueError:
                    return

        return _unsubscribe

    def _notify(
        self,
        previous: TrainingJob,
        new: TrainingJob,
        timestamp: float,
    ) -> None:
        event = StatusChangeEvent(
            job=new,
            previous_status=previous.status,
            new_status=new.status,
            timestamp=timestamp,
        )
        with self._lock:
            observers = tuple(self._observers)
        for observer in observers:
            try:
                observer(event)
            except (RuntimeError, ValueError, TypeError, OSError, LookupError):
                logger.exception("scheduler observer raised; continuing fan-out")

    # ------------------------------------------------------------------ misc

    @property
    def registry(self) -> JobRegistry:
        """Return the job registry backing this scheduler."""
        return self._registry

    @property
    def runners(self) -> RunnerRegistry:
        """Return the runner registry used to resolve job adapters."""
        return self._runners

    def get(self, job_id: JobId) -> TrainingJob:
        """Convenience: registry passthrough."""

        return self._registry.get(job_id)

    def has(self, job_id: JobId) -> bool:
        """``True`` when ``job_id`` is registered. Does not raise.

        Facade passthrough so callers don't reach through ``scheduler.registry``
        (Law of Demeter).
        """

        return self._registry.has(job_id)

    def list_jobs(
        self,
        *,
        status: TrainingStatus | None = None,
        predicate: JobFilter | None = None,
    ) -> tuple[TrainingJob, ...]:
        """Snapshot list of jobs, optionally filtered.

        Facade passthrough to :meth:`JobRegistry.list` so callers don't reach
        through ``scheduler.registry`` (Law of Demeter).
        """

        return self._registry.list(status=status, predicate=predicate)

    def shutdown(self, *, wait: bool = True) -> None:
        """Tear the scheduler down. Cancels and joins every in-flight job."""

        with self._lock:
            running = tuple(self._handles.items())
        for job_id, _ in running:
            try:
                self.cancel(job_id)
            except (SchedulerError, JobNotFoundError):
                logger.exception("error cancelling job %s during shutdown", job_id)
        self._driver.shutdown(wait=wait)
