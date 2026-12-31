#!/usr/bin/env python3
"""Flag scheduled workflows that fail on consecutive runs (issue #16701).

Context
-------
The weekly Heavy Integration Tests lane went red on 2026-10-18 and stayed red
for nine scheduled runs: the job's ``pip install -e .`` died in
``build_hooks.py`` and nobody looked, because a red scheduled run is only
visible to whoever opens the Actions tab. This script turns the Actions run
history into one decision — which scheduled workflows have failed on at least
``--min-streak`` consecutive scheduled runs — so a single cheap watcher lane
can file the alert.

Contract
--------
* Input: the ``/repos/{owner}/{repo}/actions/workflows/{file}/runs`` REST
  payload, as a bare list, wrapped in ``{"workflow_runs": [...]}``, or as the
  concatenated stream ``gh api`` with ``--jq`` produces; newest runs first or
  last. The swept window bounds the reported count — a lane failing longer than
  the window is reported at the window size, which still alerts.
* Only completed runs with ``event == "schedule"`` are evidence. A
  ``failure``/``timed_out``/``startup_failure`` verdict extends a streak and ``success``/``neutral``
  ends it; ``cancelled``/``skipped``/``action_required``/``stale`` say nothing
  about lane health, so they neither extend nor end it.
* A run repeated across concatenated payloads counts once; two different
  records sharing a run id raise :class:`ValueError`.
* First-error attribution (#17354): a streak alone does not say why the lane is
  red, so even a filed alert still made a reader open the Actions tab and walk the
  job list. ``--jobs-file`` takes the ``/actions/runs/{run}/jobs`` payloads for the
  streaking runs and the alert names the failing job and step. Attribution is
  deliberately non-fatal: a garbled job payload degrades to ``not attributed`` in
  the report plus a warning on the run, because a red watchdog would hide the very
  streak this script exists to surface. An unreadable *file* is a wiring bug and
  still exits ``2``.
* A record the watcher cannot classify raises :class:`ValueError`. The script
  never guesses, because a silently wrong "all clear" is the failure mode this
  exists to prevent.
* Sweep completeness: the watcher passes the lanes whose API sweep failed via
  ``--sweep-errors``. A lane that could not be swept is unknown, not healthy, so
  the verdict reports ``sweep_incomplete`` and withholds ``close_allowed``; the
  tracking issue may only be closed by a complete sweep that found no streak.
  Omitting the record withholds it too — an unproven sweep is an incomplete one.
* Exit codes: ``0`` once a verdict exists (alert or not) — the alert is the
  tracking issue and the run annotations, not a red watcher run; ``2`` when the
  input is unusable.

Reproduction
------------
::

    : > runs.jsonl
    : > sweep_errors.txt
    for wf in $(python3 scripts/ci/check_scheduled_failure_streak.py \\
            --list-scheduled-workflows); do
        if ! gh api "repos/OWNER/REPO/actions/workflows/$wf/runs" \\
            -f event=schedule -f status=completed -f per_page=10 \\
            --jq '.workflow_runs[]' >> runs.jsonl; then
            echo "$wf" >> sweep_errors.txt
        fi
    done
    python3 scripts/ci/check_scheduled_failure_streak.py --runs-file runs.jsonl \\
        --sweep-errors sweep_errors.txt --min-streak 2 \\
        --report scheduled_failure_report.md \\
        --status scheduled_failure_status.json

    # Then name the cause of every streaking run; the ids come from the status
    # document written above, so no extra sweep is needed for a healthy repo.
    : > jobs.jsonl
    for run in $(python3 -c 'import json;print(*[w["latest_run_id"] for w in json.load(open("scheduled_failure_status.json"))["workflows"]])'); do
        gh api "repos/OWNER/REPO/actions/runs/$run/jobs" --jq '.jobs[]' >> jobs.jsonl
    done
    python3 scripts/ci/check_scheduled_failure_streak.py --runs-file runs.jsonl \\
        --jobs-file jobs.jsonl --sweep-errors sweep_errors.txt --min-streak 2 \\
        --report scheduled_failure_report.md \\
        --status scheduled_failure_status.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

DEFAULT_MIN_STREAK = 2
DEFAULT_WORKFLOWS_DIR = Path(".github") / "workflows"
ISSUE_TITLE = "Scheduled workflows failing on consecutive runs"
FAILURE_CONCLUSIONS = frozenset({"failure", "timed_out", "startup_failure"})
CLEAR_CONCLUSIONS = frozenset({"success", "neutral"})
NON_VERDICT_CONCLUSIONS = frozenset(
    {"cancelled", "skipped", "action_required", "stale"}
)
_KNOWN_CONCLUSIONS = FAILURE_CONCLUSIONS | CLEAR_CONCLUSIONS | NON_VERDICT_CONCLUSIONS
# A job or step verdict that is not a failure. Unlike a scheduled *run*, a green
# job inside a red run is normal (only one job has to fail), so it carries no
# cause and is skipped rather than classified as evidence.
_NON_FAILURE_JOB_VERDICTS = CLEAR_CONCLUSIONS | NON_VERDICT_CONCLUSIONS


def _require_min_streak(min_streak: int) -> int:
    """Return ``min_streak`` or fail closed on a threshold that cannot be."""
    if isinstance(min_streak, bool) or not isinstance(min_streak, int):
        raise TypeError(f"min_streak must be an int, got {type(min_streak).__name__}")
    if min_streak < 1:
        raise ValueError(f"min_streak must be at least 1, got {min_streak}")
    return min_streak


def _require_positive_int(value: Any, field: str) -> int:
    """Return ``value`` when it is a genuine positive ``int``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{field} must be a positive int, got {value!r} ({type(value).__name__})"
        )
    if value < 1:
        raise ValueError(f"{field} must be positive, got {value}")
    return value


def _require_non_blank_str(value: Any, field: str) -> str:
    """Return ``value`` when it is a string with non-whitespace content."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-blank string, got {value!r}")
    return value


def _validated_streaks(streaks: Sequence[FailureStreak]) -> tuple[FailureStreak, ...]:
    """Re-check streak records before a report or status verdict trusts them.

    A streak handed to the reporter is recomputed evidence, not a cached
    verdict: a forged record (bool count, blank workflow, non-positive run
    id) must fail closed here rather than render as an alert.
    """
    validated: list[FailureStreak] = []
    for streak in streaks:
        if not isinstance(streak, FailureStreak):
            raise TypeError(
                f"streak must be a FailureStreak, got {type(streak).__name__}"
            )
        _require_non_blank_str(streak.workflow, "streak workflow")
        _require_positive_int(streak.consecutive_failures, "consecutive_failures")
        _require_positive_int(streak.latest_run_id, "latest_run_id")
        _require_non_blank_str(streak.latest_html_url, "latest_html_url")
        _require_non_blank_str(streak.earliest_created_at, "earliest_created_at")
        if streak.cause is not None:
            _validated_cause(streak.cause)
        validated.append(streak)
    return tuple(validated)


_REQUIRED_FIELDS = ("id", "name", "event", "status", "created_at", "html_url")
# A key opens a line or follows a block-item dash / flow-collection punctuation.
_SCHEDULE_KEY = re.compile(r"(?:^|[{,])[ \t]*[\"']?schedule[\"']?[ \t]*:")
_CRON_KEY = re.compile(r"(?:^|[-{\[,])[ \t]*[\"']?cron[\"']?[ \t]*:")
_COMMENT_LINE = re.compile(r"^[ \t]*#")
_JOB_REQUIRED_FIELDS = ("id", "run_id", "name", "conclusion", "html_url", "steps")
_JOB_STEP_REQUIRED_FIELDS = ("number", "name", "conclusion")
_WORKFLOW_SUFFIXES = (".yml", ".yaml")
_LANE_NAME_FORBIDDEN = frozenset({"/", "\\", " ", "\t"})


@dataclass(frozen=True)
class ScheduledRun:
    """One Actions run, normalised for streak counting."""

    workflow: str
    run_id: int
    conclusion: str
    created_at: str
    html_url: str


@dataclass(frozen=True)
class StreakCause:
    """The first failing step of a streaking run, as the job list records it."""

    job_name: str
    step_name: str | None
    job_html_url: str


@dataclass(frozen=True)
class FailureStreak:
    """A scheduled workflow whose newest scheduled runs all failed."""

    workflow: str
    consecutive_failures: int
    latest_run_id: int
    latest_html_url: str
    earliest_created_at: str
    cause: StreakCause | None = None


def _validated_cause(cause: StreakCause) -> StreakCause:
    """Return *cause* when it names a real job, or fail closed."""
    if not isinstance(cause, StreakCause):
        raise TypeError(f"cause must be a StreakCause, got {type(cause).__name__}")
    _require_non_blank_str(cause.job_name, "cause job_name")
    _require_non_blank_str(cause.job_html_url, "cause job_html_url")
    if cause.step_name is not None:
        _require_non_blank_str(cause.step_name, "cause step_name")
    return cause


def _require_sweep_verdict(sweep: SweepVerdict) -> SweepVerdict:
    """Re-check a sweep verdict before a report or status trusts it.

    ``complete`` authorises closing the tracking issue, so a forged record
    (``completeness_recorded=1``, a bare-string lane list shredded into
    characters, a blank or duplicated lane) must fail closed here rather
    than read as a complete sweep.
    """
    if not isinstance(sweep, SweepVerdict):
        raise TypeError(f"sweep must be a SweepVerdict, got {type(sweep).__name__}")
    if not isinstance(sweep.completeness_recorded, bool):
        raise TypeError(
            "completeness_recorded must be a bool, got "
            f"{sweep.completeness_recorded!r} ({type(sweep.completeness_recorded).__name__})"
        )
    if not isinstance(sweep.missing_lanes, tuple):
        raise TypeError(
            "missing_lanes must be a tuple of lane names, got "
            f"{type(sweep.missing_lanes).__name__}"
        )
    for lane in sweep.missing_lanes:
        _require_non_blank_str(lane, "missing lane")
        if not lane.endswith(_WORKFLOW_SUFFIXES) or any(
            character in _LANE_NAME_FORBIDDEN for character in lane
        ):
            raise ValueError(f"missing lane is not a workflow file name: {lane!r}")
    if len(set(sweep.missing_lanes)) != len(sweep.missing_lanes):
        raise ValueError(f"missing lanes are duplicated: {sweep.missing_lanes!r}")
    return sweep


@dataclass(frozen=True)
class SweepVerdict:
    """How much of the scheduled lane list the sweep actually read."""

    missing_lanes: tuple[str, ...] = ()
    completeness_recorded: bool = False

    def __post_init__(self) -> None:
        _require_sweep_verdict(self)

    @property
    def complete(self) -> bool:
        """Whether every scheduled lane was swept and found no streak."""
        return self.completeness_recorded and not self.missing_lanes

    @property
    def reason(self) -> str:
        """Human-readable cause of an incomplete sweep."""
        if self.missing_lanes:
            return ", ".join(f"`{lane}`" for lane in self.missing_lanes)
        return "no sweep-completeness record was supplied"


def scheduled_workflow_names(workflows_dir: Path = DEFAULT_WORKFLOWS_DIR) -> list[str]:
    """Return the workflow file names that declare a ``schedule:`` cron trigger.

    The sweep needs to know which lanes are scheduled before it asks the API,
    because a global run listing cannot prove a weekly lane is healthy — its
    earlier failures have already aged out of the window. A conservative text
    scan is used instead of a YAML parse so the watcher runs on a runner with
    no third-party packages; a false positive only costs one empty API sweep.
    Block, flow-mapping and quoted-key spellings of the trigger all count:
    a lane written in any of them that the scan missed would be invisible to
    the watch — the failure mode #16701 exists to prevent. Comment lines are
    not evidence.
    """
    if not workflows_dir.is_dir():
        raise ValueError(f"Workflow directory does not exist: {workflows_dir}")
    names: list[str] = []
    for path in sorted(
        list(workflows_dir.glob("*.yml")) + list(workflows_dir.glob("*.yaml"))
    ):
        lines = [
            line
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if not _COMMENT_LINE.match(line)
        ]
        if any(_SCHEDULE_KEY.search(line) for line in lines) and any(
            _CRON_KEY.search(line) for line in lines
        ):
            names.append(path.name)
    return names


def _validated_run(record: Any) -> ScheduledRun | None:
    """Return the normalised run, or ``None`` when it is not scheduled evidence.

    Raises:
        ValueError: the record is too malformed to classify at all.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"Run record is not an object: {record!r}")
    for field in _REQUIRED_FIELDS:
        if field not in record:
            raise ValueError(
                f"Run record is missing required field '{field}': {record!r}"
            )
    run_id = _require_positive_int(record["id"], "Run id")
    workflow = _require_non_blank_str(record["name"], f"Run {run_id} workflow name")
    created_at = _require_non_blank_str(
        record["created_at"], f"Run {run_id} created_at"
    )
    html_url = _require_non_blank_str(record["html_url"], f"Run {run_id} html_url")
    event = _require_non_blank_str(record["event"], f"Run {run_id} event")
    status = _require_non_blank_str(record["status"], f"Run {run_id} status")
    if event != "schedule" and event.strip().lower() == "schedule":
        raise ValueError(f"Run {run_id} has non-canonical event: {event!r}")
    if status != "completed" and status.strip().lower() == "completed":
        raise ValueError(f"Run {run_id} has non-canonical status: {status!r}")
    if event != "schedule" or status != "completed":
        return None
    conclusion = record["conclusion"]
    if not isinstance(conclusion, str) or not conclusion:
        raise ValueError(
            f"Completed scheduled run {run_id} of '{workflow}' has no conclusion"
        )
    if conclusion not in _KNOWN_CONCLUSIONS:
        raise ValueError(
            f"Completed scheduled run {run_id} of '{workflow}' has an "
            f"unrecognised conclusion: {conclusion!r}"
        )
    return ScheduledRun(
        workflow=workflow,
        run_id=run_id,
        conclusion=conclusion,
        created_at=created_at,
        html_url=html_url,
    )


def _unique_runs(records: Iterable[Any]) -> list[ScheduledRun]:
    """Return the scheduled evidence in *records*, one entry per run id.

    Raises:
        ValueError: a record cannot be classified, or two records share a run
            id but disagree.
    """
    unique: dict[int, ScheduledRun] = {}
    for record in records:
        run = _validated_run(record)
        if run is not None and unique.setdefault(run.run_id, run) != run:
            raise ValueError(f"Conflicting records for run id {run.run_id}")
    return list(unique.values())


def _ordered_runs(runs: Iterable[ScheduledRun]) -> list[ScheduledRun]:
    """Return the runs newest-first, by timestamp then run id."""
    return sorted(runs, key=lambda run: (run.created_at, run.run_id), reverse=True)


def _streak_length(
    ordered: Sequence[ScheduledRun],
) -> tuple[int, ScheduledRun | None, str]:
    """Return the leading failure count, its newest failure and its oldest one.

    Precondition: *ordered* is newest-first (see :func:`_ordered_runs`). The
    newest failure is the run to link, which is not always the newest run: a
    cancelled or skipped run on top says nothing about the lane's health.
    """
    consecutive = 0
    newest_failure: ScheduledRun | None = None
    oldest_failure = ""
    for run in ordered:
        if run.conclusion in FAILURE_CONCLUSIONS:
            consecutive += 1
            newest_failure = newest_failure or run
            oldest_failure = run.created_at
            continue
        if run.conclusion in NON_VERDICT_CONCLUSIONS:
            continue
        break
    return consecutive, newest_failure, oldest_failure


def _decode_json_values(payload: str) -> list[Any]:
    """Decode every JSON value in *payload* (one document, or a JSON-lines stream).

    ``gh api --jq '.workflow_runs[]'`` emits one run object per line, and a
    paged sweep concatenates those payloads, so a swept file is a stream of
    JSON values rather than a single document.

    Raises:
        ValueError: the text is not a sequence of JSON values.
    """
    decoder = json.JSONDecoder()
    values: list[Any] = []
    index = 0
    length = len(payload)
    while index < length:
        while index < length and payload[index].isspace():
            index += 1
        if index >= length:
            break
        try:
            value, index = decoder.raw_decode(payload, index)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Scheduled run payload is not valid JSON: {error}"
            ) from error
        values.append(value)
    return values


def _records_from_value(
    value: Any, *, fields: tuple[str, ...], wrapper: str, shape: str
) -> list[Any]:
    """Return the records one decoded JSON value carries for a payload shape.

    *fields* identifies a bare record, *wrapper* the key of a wrapped list, and
    *shape* names the payload in the refusal, so the run and job sweeps share one
    reader instead of restating it (#17354).
    """
    if isinstance(value, list):
        return list(value)
    if isinstance(value, Mapping):
        wrapped = value.get(wrapper)
        if isinstance(wrapped, list):
            return list(wrapped)
        if all(field in value for field in fields):
            return [value]
    raise ValueError(
        f"Scheduled {shape} payload must carry {shape} objects, a list of them, "
        f"or a '{wrapper}' list"
    )


def _load_records(
    payload: str, *, fields: tuple[str, ...], wrapper: str, shape: str
) -> list[Any]:
    """Return every record in a swept REST payload, in stream order.

    Raises:
        ValueError: the text is not JSON, or carries no records.
    """
    records: list[Any] = []
    for value in _decode_json_values(payload):
        records.extend(
            _records_from_value(value, fields=fields, wrapper=wrapper, shape=shape)
        )
    if not records:
        raise ValueError(f"Scheduled {shape} payload carries no {shape} records")
    return records


def load_runs(payload: str) -> list[Any]:
    """Return the run records carried by a REST payload.

    Accepts a bare list, the wrapped ``{"workflow_runs": [...]}`` object, a
    single run object, and any concatenation of those (JSON-lines included). An
    empty sweep is rejected: a watcher that reports "all clear" on zero records
    would be reporting on nothing.

    Raises:
        ValueError: the text is not JSON, or carries no run records.
    """
    return _load_records(
        payload, fields=_REQUIRED_FIELDS, wrapper="workflow_runs", shape="run"
    )


def sweep_error_lanes(payload: str) -> tuple[str, ...]:
    """Return the lanes recorded as unswept, sorted and de-duplicated.

    The record is the newline-separated list of workflow file names the sweep
    step appends to when the Actions API call fails for a lane; an empty record
    means every scheduled lane was read.

    Raises:
        ValueError: a line is not a workflow file name. A completeness record
            that cannot be trusted is not proof that the lanes were swept.
    """
    lanes: set[str] = set()
    for number, line in enumerate(payload.splitlines(), start=1):
        lane = line.strip()
        if not lane:
            continue
        if not lane.endswith(_WORKFLOW_SUFFIXES) or any(
            character in _LANE_NAME_FORBIDDEN for character in lane
        ):
            raise ValueError(
                f"Sweep error record line {number} is not a workflow file "
                f"name: {lane!r}"
            )
        lanes.add(lane)
    return tuple(sorted(lanes))


def scheduled_failure_streaks(
    runs: Iterable[Any], *, min_streak: int = DEFAULT_MIN_STREAK
) -> list[FailureStreak]:
    """Return every scheduled workflow failing ``min_streak`` runs in a row.

    Precondition: ``min_streak >= 1``. Results are ordered by streak length,
    then workflow name, so the worst lane is always reported first and the
    output is stable across runs.

    Raises:
        ValueError: a run record cannot be classified, or the threshold is
            below one.
    """
    min_streak = _require_min_streak(min_streak)
    by_workflow: dict[str, list[ScheduledRun]] = {}
    for run in _unique_runs(runs):
        by_workflow.setdefault(run.workflow, []).append(run)
    streaks: list[FailureStreak] = []
    for workflow, workflow_runs in by_workflow.items():
        ordered = _ordered_runs(workflow_runs)
        consecutive, newest_failure, oldest_failure = _streak_length(ordered)
        if consecutive < min_streak or newest_failure is None:
            continue
        streaks.append(
            FailureStreak(
                workflow=workflow,
                consecutive_failures=consecutive,
                latest_run_id=newest_failure.run_id,
                latest_html_url=newest_failure.html_url,
                earliest_created_at=oldest_failure,
            )
        )
    return sorted(
        streaks, key=lambda streak: (-streak.consecutive_failures, streak.workflow)
    )


def _validated_job_conclusion(value: Any, subject: str) -> str | None:
    """Return a job/step conclusion, rejecting non-strings before set lookup.

    An unhashable verdict (list/dict) would otherwise raise ``TypeError`` on
    set membership and escape the non-fatal attribution degradation in
    :func:`_attach_swept_causes`, reddening the watchdog it must not red.
    """
    if value is None or isinstance(value, str):
        return value
    raise ValueError(f"{subject} has an unrecognised conclusion: {value!r}")


def _validated_job_step(record: Any, job_id: int) -> tuple[int, str] | None:
    """Return ``(number, name)`` for a failing step, ``None`` when it says nothing.

    Raises:
        ValueError: the step cannot be classified at all.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"Job {job_id} step record is not an object: {record!r}")
    for field in _JOB_STEP_REQUIRED_FIELDS:
        if field not in record:
            raise ValueError(
                f"Job {job_id} step record is missing required field "
                f"'{field}': {record!r}"
            )
    number = _require_positive_int(record["number"], f"Job {job_id} step number")
    conclusion = _validated_job_conclusion(
        record["conclusion"], f"Job {job_id} step {number}"
    )
    if conclusion is None or conclusion in _NON_FAILURE_JOB_VERDICTS:
        return None
    if conclusion not in FAILURE_CONCLUSIONS:
        raise ValueError(
            f"Job {job_id} step {number} has an unrecognised conclusion: {conclusion!r}"
        )
    return number, _require_non_blank_str(
        record["name"], f"Job {job_id} step {number} name"
    )


def _validated_job(record: Any) -> tuple[int, int, StreakCause] | None:
    """Return ``(run_id, job_id, cause)`` for a failed job, ``None`` otherwise.

    The cause is the lowest-numbered failing step, which is what the run page
    shows first and the only part of a multi-step job a reader needs to start
    diagnosing. A failed job whose steps all say nothing (a runner that died
    before naming one, or a step-less composite failure) is still attributed at
    job level rather than dropped.

    Raises:
        ValueError: the record cannot be classified at all.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"Job record is not an object: {record!r}")
    for field in _JOB_REQUIRED_FIELDS:
        if field not in record:
            raise ValueError(
                f"Job record is missing required field '{field}': {record!r}"
            )
    job_id = _require_positive_int(record["id"], "Job id")
    run_id = _require_positive_int(record["run_id"], f"Job {job_id} run_id")
    steps = record["steps"]
    if not isinstance(steps, list):
        raise ValueError(
            f"Job {job_id} steps must be a list, got {type(steps).__name__}"
        )
    conclusion = _validated_job_conclusion(record["conclusion"], f"Job {job_id}")
    if conclusion is None or conclusion in _NON_FAILURE_JOB_VERDICTS:
        return None
    if conclusion not in FAILURE_CONCLUSIONS:
        raise ValueError(
            f"Job {job_id} of run {run_id} has an unrecognised conclusion: "
            f"{conclusion!r}"
        )
    failing = sorted(
        step
        for step in (_validated_job_step(entry, job_id) for entry in steps)
        if step is not None
    )
    return (
        run_id,
        job_id,
        StreakCause(
            job_name=_require_non_blank_str(record["name"], f"Job {job_id} name"),
            step_name=failing[0][1] if failing else None,
            job_html_url=_require_non_blank_str(
                record["html_url"], f"Job {job_id} html_url"
            ),
        ),
    )


def first_errors(job_records: Iterable[Any]) -> dict[int, StreakCause]:
    """Return the first failing job of each run, keyed by run id.

    Jobs arrive as one concatenated sweep across runs, so the run id is read from
    the record rather than assumed from the request. Where a run has more than one
    failing job, the lowest job id wins: that is the job Actions lists first, and
    a deterministic pick keeps two sweeps of the same run saying the same thing.

    Raises:
        ValueError: a job record cannot be classified, or two records describe the
            same job differently.
    """
    best: dict[int, tuple[int, StreakCause]] = {}
    seen: dict[tuple[int, int], StreakCause] = {}
    for record in job_records:
        job = _validated_job(record)
        if job is None:
            continue
        run_id, job_id, cause = job
        if seen.setdefault((run_id, job_id), cause) != cause:
            raise ValueError(f"Conflicting records for job id {job_id} of run {run_id}")
        current = best.get(run_id)
        if current is None or job_id < current[0]:
            best[run_id] = (job_id, cause)
    return {run_id: job_cause for run_id, (_, job_cause) in best.items()}


def load_job_records(payload: str) -> list[Any]:
    """Return the job records carried by a swept ``/actions/runs/{run}/jobs`` payload.

    Accepts the same shapes as :func:`load_runs` -- a bare list, the wrapped
    ``{"jobs": [...]}`` object, a single job object, and any concatenation of
    those, which is what one ``gh api --jq '.jobs[]'`` call per streaking run
    leaves behind. An empty record is rejected so a caller cannot report "no
    cause" as though it had read the job list.

    Raises:
        ValueError: the text is not JSON, or carries no job records.
    """
    return _load_records(
        payload, fields=_JOB_REQUIRED_FIELDS, wrapper="jobs", shape="job"
    )


def attach_causes(
    streaks: Sequence[FailureStreak], causes: Mapping[int, StreakCause]
) -> tuple[FailureStreak, ...]:
    """Return *streaks* carrying the cause swept for their linked run.

    A streak whose run is absent from *causes* keeps ``cause is None``, which the
    reporter renders as ``not attributed`` — the alert says what it could not read
    instead of leaving the reader to guess whether there was nothing to read.

    Raises:
        TypeError: *causes* is not a mapping, or carries a non-cause value.
        ValueError: a streak or cause record is forged or malformed.
    """
    if not isinstance(causes, Mapping):
        raise TypeError(f"causes must be a mapping, got {type(causes).__name__}")
    for run_id, swept in causes.items():
        _require_positive_int(run_id, "cause run id")
        _validated_cause(swept)
    attached: list[FailureStreak] = []
    for streak in _validated_streaks(streaks):
        cause = causes.get(streak.latest_run_id)
        attached.append(
            streak if cause is None else replace(streak, cause=_validated_cause(cause))
        )
    return tuple(attached)


def _cause_cell(streak: FailureStreak) -> str:
    """Render one streak's cause, naming the gap when there is none."""
    cause = streak.cause
    if cause is None:
        return "not attributed"
    if cause.step_name is None:
        return f"`{cause.job_name}` (job level)"
    return f"`{cause.job_name}` / `{cause.step_name}`"


def _first_error_field(streak: FailureStreak) -> dict[str, Any] | None:
    """The machine-readable cause, or ``None`` when the sweep could not read one."""
    if streak.cause is None:
        return None
    return {"job": streak.cause.job_name, "step": streak.cause.step_name}


def render_report(
    streaks: Sequence[FailureStreak],
    *,
    min_streak: int,
    sweep: SweepVerdict = SweepVerdict(),
) -> str:
    """Render the Markdown alert body, or the all-clear note when none alert.

    An incomplete sweep is named in the report: silence about a lane that could
    not be read must never be quoted as proof that the lane is green.
    """
    min_streak = _require_min_streak(min_streak)
    streaks = _validated_streaks(streaks)
    sweep = _require_sweep_verdict(sweep)
    lines = [
        "## Scheduled workflow failure streaks",
        "",
        f"Alert threshold: {min_streak} consecutive failed scheduled runs.",
        "",
    ]
    if not streaks:
        if sweep.missing_lanes:
            lines.append(
                "No failure streak was observed in the lanes that were swept — but "
                "this sweep is **incomplete**, so it is not an all clear and the "
                "tracking issue stays open."
            )
        else:
            lines.append(
                "All clear — no scheduled workflow has failed on consecutive runs. "
                "The watcher closes this issue once a later sweep reports no alerts."
            )
    else:
        lines.append(
            "These scheduled workflows keep running on schedule and keep failing. "
            "A red scheduled run is invisible unless someone opens the Actions tab, "
            "which is why #16701 festered for nine weeks."
        )
        lines += [
            "",
            "| Workflow | Consecutive failures | Latest failing run | First "
            "failure | First error |",
            "| --- | ---: | --- | --- | --- |",
        ]
        for streak in streaks:
            lines.append(
                f"| `{streak.workflow}` | {streak.consecutive_failures} | "
                f"[{streak.latest_run_id}]({streak.latest_html_url}) | "
                f"{streak.earliest_created_at} | {_cause_cell(streak)} |"
            )
    if sweep.missing_lanes:
        lines += [
            "",
            "### Lanes that could not be swept",
            "",
            "The Actions API failed for these scheduled workflows, so their health "
            "is unknown rather than green:",
            "",
        ]
        lines += [f"- `{lane}`" for lane in sweep.missing_lanes]
    lines += [
        "",
        "Filed by **Scheduled Failure Watch** "
        "(`scripts/ci/check_scheduled_failure_streak.py`).",
    ]
    return "\n".join(lines) + "\n"


def _emit_annotations(
    streaks: Sequence[FailureStreak],
    *,
    min_streak: int,
    sweep: SweepVerdict = SweepVerdict(),
) -> None:
    """Write workflow commands so the run page carries the alert itself."""
    min_streak = _require_min_streak(min_streak)
    streaks = _validated_streaks(streaks)
    sweep = _require_sweep_verdict(sweep)
    if not sweep.complete:
        print(
            f"::warning title=Scheduled failure sweep::Sweep incomplete — "
            f"{sweep.reason}"
        )
    if not streaks:
        print(
            f"::notice title=Scheduled failure streak::No scheduled workflow "
            f"has failed {min_streak} consecutive scheduled runs."
        )
        return
    for streak in streaks:
        print(
            "::warning title=Scheduled failure streak::"
            f"{streak.workflow} failed {streak.consecutive_failures} consecutive "
            f"scheduled runs (latest {streak.latest_run_id}): {streak.latest_html_url}"
            f" — first error: {_cause_cell(streak)}"
        )


def _append_step_summary(body: str) -> None:
    """Mirror the report into the job summary when running inside Actions."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(body)
    except OSError as error:  # pragma: no cover - summary is best-effort
        print(f"::warning::Could not write the job summary: {error}", file=sys.stderr)


def _status_document(
    streaks: Sequence[FailureStreak],
    *,
    min_streak: int,
    sweep: SweepVerdict = SweepVerdict(),
) -> dict[str, Any]:
    min_streak = _require_min_streak(min_streak)
    streaks = _validated_streaks(streaks)
    sweep = _require_sweep_verdict(sweep)
    return {
        "alert": bool(streaks),
        "min_streak": min_streak,
        "title": ISSUE_TITLE,
        "sweep_incomplete": not sweep.complete,
        "missing_lanes": list(sweep.missing_lanes),
        "close_allowed": sweep.complete and not streaks,
        "workflows": [
            {
                "workflow": streak.workflow,
                "consecutive_failures": streak.consecutive_failures,
                "latest_run_id": streak.latest_run_id,
                "first_error": _first_error_field(streak),
            }
            for streak in streaks
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the watcher command line."""
    parser = argparse.ArgumentParser(
        description="Flag scheduled workflows failing on consecutive runs."
    )
    parser.add_argument(
        "--runs-file",
        type=Path,
        default=None,
        help="REST payload file; reads stdin when omitted.",
    )
    parser.add_argument(
        "--sweep-errors",
        type=Path,
        default=None,
        help="Newline list of lanes whose API sweep failed; without this record "
        "the verdict cannot authorise closing the tracking issue.",
    )
    parser.add_argument(
        "--jobs-file",
        type=Path,
        default=None,
        help="Job payloads swept for the streaking runs; names the failing job "
        "and step in the alert. Without it every streak reads 'not attributed'.",
    )
    parser.add_argument(
        "--list-scheduled-workflows",
        action="store_true",
        help="Print the scheduled workflow file names in the checkout and exit.",
    )
    parser.add_argument(
        "--workflows-dir",
        type=Path,
        default=DEFAULT_WORKFLOWS_DIR,
        help="Workflow directory scanned by --list-scheduled-workflows.",
    )
    parser.add_argument(
        "--min-streak",
        type=int,
        default=DEFAULT_MIN_STREAK,
        help=f"Consecutive scheduled failures required to alert (default: {DEFAULT_MIN_STREAK}).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Write the Markdown alert body here (for the tracking issue).",
    )
    parser.add_argument(
        "--status",
        type=Path,
        default=None,
        help="Write the machine-readable verdict here.",
    )
    return parser.parse_args(argv)


def _read_payload(path: Path | None) -> str:
    if path is None:
        return sys.stdin.read()
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(
            f"Cannot read scheduled run payload from {path}: {error}"
        ) from error


def _sweep_verdict(path: Path | None) -> SweepVerdict:
    """Build the completeness verdict from the sweep's failed-lane record.

    There is no stdin fallback here on purpose: a record the caller did not
    point at proves nothing, so it yields an incomplete verdict rather than an
    empty one.

    Raises:
        ValueError: the record cannot be read or is not a lane list.
    """
    if path is None:
        return SweepVerdict()
    try:
        payload = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(
            f"Cannot read sweep error record from {path}: {error}"
        ) from error
    return SweepVerdict(
        missing_lanes=sweep_error_lanes(payload), completeness_recorded=True
    )


def _attach_swept_causes(
    streaks: Sequence[FailureStreak], path: Path | None
) -> tuple[FailureStreak, ...]:
    """Attach the first error of every streaking run named in *path*.

    A missing file is a wiring bug and raises, but unreadable *content* only costs
    the attribution: the streak verdict is already computed from run evidence, and
    a red watchdog would bury the streak it exists to report (#17354).

    Raises:
        OSError: the caller named a job payload that is not there.
    """
    if path is None:
        return tuple(streaks)
    if not path.is_file():
        raise OSError(f"Cannot read scheduled job payload from {path}")
    try:
        causes = first_errors(load_job_records(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        print(
            f"::warning title=Scheduled failure causes::First-error sweep is "
            f"unusable ({error}); streaks are reported without a cause",
            file=sys.stderr,
        )
        return tuple(streaks)
    return attach_causes(streaks, causes)


def main(argv: list[str] | None = None) -> int:
    """Evaluate the payload and emit the report, annotations and status file."""
    args = parse_args(argv)
    if args.list_scheduled_workflows:
        try:
            names = scheduled_workflow_names(args.workflows_dir)
        except (OSError, ValueError) as error:
            print(f"::error::{error}", file=sys.stderr)
            return 2
        for name in names:
            print(name)
        return 0
    try:
        runs = load_runs(_read_payload(args.runs_file))
        streaks = scheduled_failure_streaks(runs, min_streak=args.min_streak)
        sweep = _sweep_verdict(args.sweep_errors)
        alerted: Sequence[FailureStreak] = _attach_swept_causes(streaks, args.jobs_file)
    except (OSError, ValueError) as error:
        print(f"::error::{error}", file=sys.stderr)
        return 2
    report = render_report(alerted, min_streak=args.min_streak, sweep=sweep)
    if args.report is not None:
        args.report.write_text(report, encoding="utf-8")
    if args.status is not None:
        args.status.write_text(
            json.dumps(
                _status_document(alerted, min_streak=args.min_streak, sweep=sweep),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        print(report)
    _append_step_summary(report)
    _emit_annotations(alerted, min_streak=args.min_streak, sweep=sweep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
