"""Dashboard controller that runs its own jobs, one at a time, on this machine."""

from __future__ import annotations

import logging
import threading
from queue import SimpleQueue

from src.shared.python.training import (
    CompatibilityChecker,
    DatasetRegistry,
    JobId,
    JobRegistry,
    Scheduler,
    SchedulerError,
    TrainingConfig,
    TrainingJob,
    TrainingStatus,
)
from src.shared.python.training.errors import TrainingError
from src.shared.python.training.metrics import TrainingMetric
from src.shared.python.training.runtime import InProcessDriver, RunnerRegistry

from .controller import TrainingDashboardController

logger = logging.getLogger(__name__)


class _MetricFeed:
    """Hands one job's metrics to the dashboard; the scheduler owns its status."""

    def __init__(self, controller: TrainingDashboardController, job_id: JobId) -> None:
        self._controller = controller
        self._job_id = job_id

    def emit_metric(self, metric: TrainingMetric) -> None:
        """Forward the metric to the dashboard for this job."""
        self._controller.ingest_metric(self._job_id, metric)

    def emit_status(
        self, status: TrainingStatus, *, message: str | None = None
    ) -> None:
        """Log the runner's status while the scheduler owns state transitions."""
        logger.info("job %s: %s %s", self._job_id.value, status.value, message or "")


class LocalTrainingController(TrainingDashboardController):
    """Starts each submitted job in turn and records how it ended.

    ``Scheduler.submit`` only queues a job. Without this worker nothing would
    start it, and nothing would move it out of ``RUNNING`` when it finished.

    The scheduler serializes handle publication with cancellation. If a job
    is cancelled during driver startup, its handle is cancelled on publication
    without reviving the registry entry. Closing admission before sweeping
    jobs prevents the worker from starting another queued job; completion of
    a snapshot job during the sweep is harmless. Close never waits for startup.

    Args:
        dataset_registry: Datasets the dashboard offers.
        runners: Adapters that may run the jobs.
    """

    __slots__ = ("_close_lock", "_closed", "_waiting")

    def __init__(
        self, dataset_registry: DatasetRegistry, runners: RunnerRegistry
    ) -> None:
        scheduler = Scheduler(
            registry=JobRegistry(),
            runners=runners,
            driver=InProcessDriver(runners, max_workers=1),
            progress_sink_factory=lambda job: _MetricFeed(self, job.job_id),
        )
        super().__init__(scheduler, dataset_registry, CompatibilityChecker())
        self._close_lock = threading.Lock()
        self._closed = threading.Event()
        self._waiting: SimpleQueue[JobId | None] = SimpleQueue()
        threading.Thread(
            target=self._run_jobs, name="training-jobs", daemon=True
        ).start()

    def submit_job(
        self, config: TrainingConfig, target_engine: str | None = None
    ) -> TrainingJob:
        """Queue the job; it starts once the jobs before it have ended."""
        job = super().submit_job(config, target_engine)
        self._waiting.put(job.job_id)
        return job

    def close(self) -> None:
        """Ask the running job to stop, and start no more. Idempotent."""
        super().close()
        with self._close_lock:
            if self._closed.is_set():
                return
            # Close admission before taking the cancellation snapshot.
            self._closed.set()
            self._waiting.put(None)
        for job in self._scheduler.list_jobs():
            if not job.status.is_terminal:
                self._cancel_if_active(job.job_id)

    def _run_jobs(self) -> None:
        while (job_id := self._waiting.get()) is not None:
            if self._closed.is_set():
                return
            if self._scheduler.get(job_id).status is not TrainingStatus.QUEUED:
                continue  # cancelled while it waited
            try:
                self._scheduler.start(job_id)
            except TrainingError:
                logger.exception("job %s could not be run", job_id.value)
                continue
            if self._closed.is_set():
                self._cancel_if_active(job_id)
            try:
                self._scheduler.collect(job_id)
            except TrainingError:
                logger.exception("job %s could not be run", job_id.value)

    def _cancel_if_active(self, job_id: JobId) -> None:
        """Tolerate completion or cancellation after taking the close snapshot."""
        try:
            self._scheduler.cancel(job_id)
        except SchedulerError:
            if not self._scheduler.get(job_id).status.is_terminal:
                raise
