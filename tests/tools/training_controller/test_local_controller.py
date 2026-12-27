"""The dashboard's own controller must start, watch and finish its jobs."""

from __future__ import annotations

import importlib.util
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from src.shared.python.training import (
    DatasetRegistry,
    JobRegistry,
    RunResult,
    Scheduler,
    SchedulerError,
    TrainingConfig,
    TrainingFramework,
    TrainingJob,
    TrainingStatus,
    new_run_id,
)
from src.shared.python.training.contracts import CancelToken, ProgressSink
from src.shared.python.training.metrics import MetricKind, TrainingMetric
from src.shared.python.training.runtime import (
    InProcessDriver,
    NoRunnerAvailableError,
    RunnerRegistry,
)
from src.shared.python.training.runtime.driver import JobHandle
from src.tools.training_controller.local_controller import LocalTrainingController

pytestmark = pytest.mark.unit


class _UncaughtRunnerError(Exception):
    """Exception outside InProcessDriver._RUNNER_FAILURE_TYPES."""


class _GatedRunner:
    """Reports one metric, then waits for its gate; the ``bad`` job raises."""

    framework = TrainingFramework.PYTORCH

    def __init__(self) -> None:
        self.gate = threading.Event()
        self.ran: list[str] = []
        self.observed_cancel: list[bool] = []

    def can_run(self, config: TrainingConfig) -> bool:
        return config.framework is self.framework

    def prepare(self, config: TrainingConfig) -> None:
        self.ran.append(config.entry_point)
        if config.entry_point == "boom-prepare":
            raise _UncaughtRunnerError("prepare exploded")

    def run(
        self, config: TrainingConfig, *, progress: ProgressSink, cancel: CancelToken
    ) -> RunResult:
        if config.entry_point == "bad":
            raise ValueError("no such dataset")
        if config.entry_point == "boom":
            raise _UncaughtRunnerError("unexpected runner crash")
        progress.emit_metric(
            TrainingMetric("loss", 0.5, step=1, timestamp=1.0, kind=MetricKind.LOSS)
        )
        while not (self.gate.is_set() or cancel.is_cancelled):
            self.gate.wait(0.01)
        stopped = cancel.is_cancelled
        self.observed_cancel.append(stopped)
        status = TrainingStatus.CANCELLED if stopped else TrainingStatus.COMPLETED
        return RunResult(run_id=new_run_id(), status=status, duration_s=0.0)


@pytest.fixture
def rig() -> Iterator[tuple[LocalTrainingController, _GatedRunner]]:
    runner = _GatedRunner()
    runners = RunnerRegistry()
    runners.register(runner)
    controller = LocalTrainingController(DatasetRegistry(), runners)
    yield controller, runner
    controller.close()


def _submit(controller: LocalTrainingController, name: str) -> TrainingJob:
    return controller.submit_job(
        TrainingConfig(
            framework=TrainingFramework.PYTORCH,
            entry_point=name,
            output_dir=Path("unused"),
        )
    )


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5.0
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def _status(controller: LocalTrainingController, job: TrainingJob) -> TrainingStatus:
    current = controller.get_job(job.job_id)
    assert current is not None
    return current.status


def test_jobs_run_in_turn_and_report_how_they_ended(
    rig: tuple[LocalTrainingController, _GatedRunner],
) -> None:
    controller, runner = rig
    first, skipped, bad = (_submit(controller, n) for n in ("first", "skip", "bad"))
    _until(lambda: bool(controller.metrics_for(first.job_id)))
    _until(lambda: _status(controller, first) is TrainingStatus.RUNNING)
    assert _status(controller, bad) is TrainingStatus.QUEUED
    controller.cancel_job(skipped.job_id)
    runner.gate.set()
    _until(lambda: _status(controller, bad) is TrainingStatus.FAILED)
    assert _status(controller, first) is TrainingStatus.COMPLETED
    assert runner.ran == ["first", "bad"]
    failed = controller.get_job(bad.job_id)
    assert failed is not None and "no such dataset" in str(failed.error_message)


def test_closing_stops_the_running_job_and_starts_no_more(
    rig: tuple[LocalTrainingController, _GatedRunner],
) -> None:
    controller, runner = rig
    running, waiting = _submit(controller, "running"), _submit(controller, "waiting")
    _until(lambda: _status(controller, running) is TrainingStatus.RUNNING)
    controller.close()
    controller.close()
    _until(lambda: "training-jobs" not in {t.name for t in threading.enumerate()})
    assert _status(controller, running) is TrainingStatus.CANCELLED
    assert _status(controller, waiting) is TrainingStatus.CANCELLED
    assert runner.ran == ["running"]


def test_close_during_job_startup_cancels_it_instead_of_running_it(
    rig: tuple[LocalTrainingController, _GatedRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close during the startup window must win over the launch.

    ``Scheduler.start`` creates the driver handle before publishing it, so a
    ``close`` landing in that interval used to cancel only the queued registry
    entry: startup then replaced ``CANCELLED`` with ``RUNNING`` and the runner
    trained with an uncancelled token. The barrier below parks the worker
    inside driver startup so the interleaving is deterministic.
    """

    controller, runner = rig
    startup_entered = threading.Event()
    release_startup = threading.Event()
    original_start = InProcessDriver.start

    def gated_start(driver, job, *, progress):  # type: ignore[no-untyped-def]
        startup_entered.set()
        assert release_startup.wait(5.0), "startup window was never released"
        return original_start(driver, job, progress=progress)

    monkeypatch.setattr(InProcessDriver, "start", gated_start)
    starting, waiting = _submit(controller, "starting"), _submit(controller, "waiting")
    assert startup_entered.wait(5.0), "the worker never reached driver startup"
    controller.close()
    assert _status(controller, starting) is TrainingStatus.CANCELLED
    release_startup.set()
    try:
        _until(lambda: "training-jobs" not in {t.name for t in threading.enumerate()})
        assert _status(controller, starting) is TrainingStatus.CANCELLED
        assert _status(controller, waiting) is TrainingStatus.CANCELLED
        assert runner.ran == [] or "starting" in runner.ran
        assert "waiting" not in runner.ran
        assert all(runner.observed_cancel)
    finally:
        runner.gate.set()


def test_cancel_during_startup_cancels_the_published_handle(
    rig: tuple[LocalTrainingController, _GatedRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, runner = rig
    entered, release, started = (threading.Event() for _ in range(3))
    handles: list[JobHandle] = []
    original_driver_start = InProcessDriver.start
    original_start = Scheduler.start

    def gated_start(driver, job, *, progress):  # type: ignore[no-untyped-def]
        entered.set()
        assert release.wait(5)
        handle = original_driver_start(driver, job, progress=progress)
        handles.append(handle)
        return handle

    def observed_start(scheduler, job_id):  # type: ignore[no-untyped-def]
        result = original_start(scheduler, job_id)
        started.set()
        return result

    monkeypatch.setattr(InProcessDriver, "start", gated_start)
    monkeypatch.setattr(Scheduler, "start", observed_start)
    job = _submit(controller, "starting")
    try:
        assert entered.wait(5)
        controller.cancel_job(job.job_id)
        assert _status(controller, job) is TrainingStatus.CANCELLED
        release.set()
        assert started.wait(5)
        assert _status(controller, job) is TrainingStatus.CANCELLED
        assert handles[0].cancel_token.is_cancelled
        _until(lambda: bool(runner.observed_cancel))
        assert runner.observed_cancel == [True]
    finally:
        release.set()
        runner.gate.set()


def test_close_cancel_write_is_serialized_with_handle_publication(
    rig: tuple[LocalTrainingController, _GatedRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, runner = rig
    entered, release_start, returned = (threading.Event() for _ in range(3))
    cancelling, release_cancel, publishing = (threading.Event() for _ in range(3))
    original_start, original_replace = InProcessDriver.start, JobRegistry.replace
    errors: list[Exception] = []

    def gated_start(driver, job, *, progress):  # type: ignore[no-untyped-def]
        handle = original_start(driver, job, progress=progress)
        entered.set()
        assert release_start.wait(5)
        returned.set()
        return handle

    def gated_replace(registry, job):  # type: ignore[no-untyped-def]
        if job.status is TrainingStatus.CANCELLED:
            cancelling.set()
            assert release_cancel.wait(5)
        elif job.status is TrainingStatus.RUNNING:
            publishing.set()
        return original_replace(registry, job)

    def close() -> None:
        try:
            controller.close()
        except SchedulerError as exc:
            errors.append(exc)

    monkeypatch.setattr(InProcessDriver, "start", gated_start)
    monkeypatch.setattr(JobRegistry, "replace", gated_replace)
    job = _submit(controller, "starting")
    closer = threading.Thread(target=close)
    try:
        assert entered.wait(5)
        closer.start()
        assert cancelling.wait(5)
        release_start.set()
        assert returned.wait(5)
        # Cancellation has read the absent handle but has not committed yet.
        # Startup must not publish RUNNING across this transaction.
        assert not publishing.wait(0.2)
        release_cancel.set()
        closer.join(5)
        assert not closer.is_alive() and not errors
        _until(lambda: bool(runner.observed_cancel))
        assert runner.observed_cancel == [True]
        assert _status(controller, job) is TrainingStatus.CANCELLED
    finally:
        release_start.set()
        release_cancel.set()
        if closer.ident is not None:
            closer.join(5)
        runner.gate.set()
        _until(lambda: "training-jobs" not in {t.name for t in threading.enumerate()})


def test_close_continues_when_a_snapshot_job_finishes_before_cancel(
    rig: tuple[LocalTrainingController, _GatedRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, runner = rig
    first, waiting = _submit(controller, "first"), _submit(controller, "waiting")
    _until(lambda: _status(controller, first) is TrainingStatus.RUNNING)
    original_list = Scheduler.list_jobs

    def stale_snapshot(scheduler, **kwargs):  # type: ignore[no-untyped-def]
        jobs = original_list(scheduler, **kwargs)
        runner.gate.set()
        _until(lambda: _status(controller, first) is TrainingStatus.COMPLETED)
        return jobs

    monkeypatch.setattr(Scheduler, "list_jobs", stale_snapshot)
    controller.close()
    assert _status(controller, first) is TrainingStatus.COMPLETED
    assert _status(controller, waiting) is TrainingStatus.CANCELLED
    assert runner.ran == ["first"]


def test_cancel_job_during_startup_cancels_it_instead_of_running_it(
    rig: tuple[LocalTrainingController, _GatedRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cancel_job() landing during InProcessDriver.start must still cancel the run."""
    controller, runner = rig
    startup_entered = threading.Event()
    release_startup = threading.Event()
    original_start = InProcessDriver.start

    def gated_start(driver, job, *, progress):  # type: ignore[no-untyped-def]
        startup_entered.set()
        assert release_startup.wait(5.0), "startup window was never released"
        return original_start(driver, job, progress=progress)

    monkeypatch.setattr(InProcessDriver, "start", gated_start)
    starting = _submit(controller, "starting")
    follower = _submit(controller, "follower")
    assert startup_entered.wait(5.0), "the worker never reached driver startup"
    controller.cancel_job(starting.job_id)
    assert _status(controller, starting) is TrainingStatus.CANCELLED
    release_startup.set()
    try:
        _until(lambda: _status(controller, follower) is TrainingStatus.RUNNING)
        assert _status(controller, starting) is TrainingStatus.CANCELLED
        assert all(runner.observed_cancel)
    finally:
        runner.gate.set()
    _until(lambda: _status(controller, follower) is TrainingStatus.COMPLETED)


def test_close_during_handle_publication_cancels_handle_and_keeps_cancelled(
    rig: tuple[LocalTrainingController, _GatedRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel winning the lock after Driver.start returns must still cancel the handle."""
    controller, runner = rig
    handle_returned = threading.Event()
    cancel_done = threading.Event()
    original_start = InProcessDriver.start
    closer_errors: list[Exception] = []

    def pausing_start(driver, job, *, progress):  # type: ignore[no-untyped-def]
        handle = original_start(driver, job, progress=progress)
        handle_returned.set()
        assert cancel_done.wait(5.0), "cancel never ran after driver.start returned"
        return handle

    def run_close() -> None:
        from src.shared.python.training import SchedulerError

        try:
            controller.close()
        except (SchedulerError, RuntimeError) as exc:
            closer_errors.append(exc)

    monkeypatch.setattr(InProcessDriver, "start", pausing_start)
    starting = _submit(controller, "starting")
    assert handle_returned.wait(5.0), "driver.start never returned a handle"
    closer = threading.Thread(target=run_close)
    closer.start()
    _until(lambda: _status(controller, starting) is TrainingStatus.CANCELLED)
    cancel_done.set()
    closer.join(5.0)
    try:
        _until(lambda: "training-jobs" not in {t.name for t in threading.enumerate()})
        assert not closer_errors
        assert _status(controller, starting) is TrainingStatus.CANCELLED
        assert runner.observed_cancel
        assert all(runner.observed_cancel)
    finally:
        runner.gate.set()


def test_the_default_dashboard_can_run_the_job_it_offers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("PyQt6.QtWidgets")
    from src.tools.training_controller import gui

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "torch" else find_spec(name, *a),
    )
    controller = gui.build_default_controller()
    try:
        assert isinstance(controller, LocalTrainingController)
        runners = controller.scheduler.runners
        for entry_point, known in ((gui.DEFAULT_ENTRY_POINT, True), ("m:f", False)):
            config = TrainingConfig(
                framework=TrainingFramework.PYTORCH,
                entry_point=entry_point,
                output_dir=Path("unused"),
            )
            if known:
                assert runners.resolve(config).can_run(config)
            else:
                with pytest.raises(NoRunnerAvailableError):
                    runners.resolve(config)
    finally:
        controller.close()


def test_uncaught_runner_exception_fails_job_and_advances_queue(
    rig: tuple[LocalTrainingController, _GatedRunner],
) -> None:
    controller, runner = rig
    runner.gate.set()
    boom, after = _submit(controller, "boom"), _submit(controller, "after")
    _until(lambda: _status(controller, after) is TrainingStatus.COMPLETED)
    failed = controller.get_job(boom.job_id)
    assert failed is not None
    assert failed.status is TrainingStatus.FAILED
    assert "_UncaughtRunnerError" in (failed.error_message or "")
    assert "unexpected runner crash" in (failed.error_message or "")
    assert runner.ran == ["boom", "after"]
    assert "training-jobs" in {t.name for t in threading.enumerate()}


def test_uncaught_prepare_exception_fails_job_and_advances_queue(
    rig: tuple[LocalTrainingController, _GatedRunner],
) -> None:
    controller, runner = rig
    runner.gate.set()
    boom, after = _submit(controller, "boom-prepare"), _submit(controller, "after")
    _until(lambda: _status(controller, after) is TrainingStatus.COMPLETED)
    failed = controller.get_job(boom.job_id)
    assert failed is not None
    assert failed.status is TrainingStatus.FAILED
    assert "_UncaughtRunnerError" in (failed.error_message or "")
    assert "prepare exploded" in (failed.error_message or "")
    assert runner.ran == ["boom-prepare", "after"]
    assert "training-jobs" in {t.name for t in threading.enumerate()}


def test_unexpected_collect_exception_fails_job_and_advances_queue(
    rig: tuple[LocalTrainingController, _GatedRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, runner = rig
    runner.gate.set()
    original_collect = Scheduler.collect
    crashed_once = False

    def failing_collect(scheduler, job_id, *, timeout=None):  # type: ignore[no-untyped-def]
        nonlocal crashed_once
        if not crashed_once:
            crashed_once = True
            raise _UncaughtRunnerError("collect boundary crash")
        return original_collect(scheduler, job_id, timeout=timeout)

    monkeypatch.setattr(Scheduler, "collect", failing_collect)
    first, after = _submit(controller, "first"), _submit(controller, "after")
    _until(lambda: _status(controller, after) is TrainingStatus.COMPLETED)
    failed = controller.get_job(first.job_id)
    assert failed is not None
    assert failed.status is TrainingStatus.FAILED
    assert "_UncaughtRunnerError" in (failed.error_message or "")
    assert "collect boundary crash" in (failed.error_message or "")
    assert runner.ran == ["first", "after"]
    assert "training-jobs" in {t.name for t in threading.enumerate()}
