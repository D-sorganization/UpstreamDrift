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
  ``failure``/``timed_out`` verdict extends a streak and ``success``/``neutral``
  ends it; ``cancelled``/``skipped``/``action_required`` say nothing about lane
  health, so they neither extend nor end it.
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
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

DEFAULT_MIN_STREAK = 2
DEFAULT_WORKFLOWS_DIR = Path(".github") / "workflows"
ISSUE_TITLE = "Scheduled workflows failing on consecutive runs"
FAILURE_CONCLUSIONS = frozenset({"failure", "timed_out", "startup_failure"})
IGNORED_CONCLUSIONS: Final[frozenset[str]] = frozenset(
    {"success", "cancelled", "skipped", "neutral", "stale", "action_required"}
)
ALLOWED_CONCLUSIONS: Final[frozenset[str]] = FAILURE_CONCLUSIONS | IGNORED_CONCLUSIONS
ACTIVE_WORKFLOW_STATES: Final[frozenset[str]] = frozenset({"active"})
DISABLED_WORKFLOW_STATES: Final[frozenset[str]] = frozenset(
    {"disabled", "disabled_manually", "disabled_inactivity", "disabled_fork"}
)
ALLOWED_WORKFLOW_STATES: Final[frozenset[str]] = (
    ACTIVE_WORKFLOW_STATES | DISABLED_WORKFLOW_STATES
)
REQUIRED_RUN_KEYS: Final[frozenset[str]] = frozenset(
    {"event", "status", "conclusion", "created_at", "html_url", "id"}
)
MAX_CONTAINER_DEPTH: Final[int] = 16
MAX_THRESHOLD: Final[int] = 10_000
MAX_RUN_ID: Final[int] = (1 << 63) - 1
_ISO_8601_TZ_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$"
)
CLEAR_CONCLUSIONS = frozenset({"success", "neutral"})
NON_VERDICT_CONCLUSIONS = frozenset({"cancelled", "skipped", "action_required"})
_REQUIRED_FIELDS = ("id", "name", "event", "status", "created_at", "html_url")
_SCHEDULE_KEY = re.compile(r"^[ \t]+schedule:[ \t]*(?:#.*)?$")
_CRON_ENTRY = re.compile(r"^[ \t]+-[ \t]+cron:")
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
class FailureStreak:
    """A scheduled workflow whose newest scheduled runs all failed."""

    workflow: str
    consecutive_failures: int
    latest_run_id: int
    latest_html_url: str
    earliest_created_at: str


@dataclass(frozen=True)
class SweepVerdict:
    """How much of the scheduled lane list the sweep actually read."""

    missing_lanes: tuple[str, ...] = ()
    completeness_recorded: bool = False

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
    """
    if not workflows_dir.is_dir():
        raise ValueError(f"Workflow directory does not exist: {workflows_dir}")
    names: list[str] = []
    for path in sorted(
        list(workflows_dir.glob("*.yml")) + list(workflows_dir.glob("*.yaml"))
    ):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if any(_SCHEDULE_KEY.match(line) for line in lines) and any(
            _CRON_ENTRY.match(line) for line in lines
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
    run_id = record["id"]
    if isinstance(run_id, bool) or not isinstance(run_id, int):
        raise ValueError(f"Run record has a non-integer id: {run_id!r}")
    workflow = record["name"]
    if not isinstance(workflow, str) or not workflow:
        raise ValueError(f"Run {run_id} has no workflow name")
    created_at = record["created_at"]
    html_url = record["html_url"]
    if not isinstance(created_at, str) or not isinstance(html_url, str):
        raise ValueError(f"Run {run_id} has malformed timestamp or URL metadata")
    if record["event"] != "schedule" or record["status"] != "completed":
        return None
    conclusion = record["conclusion"]
    if not isinstance(conclusion, str) or not conclusion:
        raise ValueError(
            f"Completed scheduled run {run_id} of '{workflow}' has no conclusion"
        )
    return ScheduledRun(
        workflow=workflow,
        run_id=run_id,
        conclusion=conclusion,
        created_at=created_at,
        html_url=html_url,
    )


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


def _records_from_value(value: Any) -> list[Any]:
    """Return the run records carried by one decoded JSON value."""
    if isinstance(value, list):
        return list(value)
    if isinstance(value, Mapping):
        wrapped = value.get("workflow_runs")
        if isinstance(wrapped, list):
            return list(wrapped)
        if all(field in value for field in _REQUIRED_FIELDS):
            return [value]
    raise ValueError(
        "Scheduled run payload must carry run objects, a list of them, "
        "or a 'workflow_runs' list"
    )


def load_runs(payload: str) -> list[Any]:
    """Return the run records carried by a REST payload.

    Accepts a bare list, the wrapped ``{"workflow_runs": [...]}`` object, a
    single run object, and any concatenation of those (JSON-lines included). An
    empty sweep is rejected: a watcher that reports "all clear" on zero records
    would be reporting on nothing.

    Raises:
        ValueError: the text is not JSON, or carries no run records.
    """
    records: list[Any] = []
    for value in _decode_json_values(payload):
        records.extend(_records_from_value(value))
    if not records:
        raise ValueError("Scheduled run payload carries no run records")
    return records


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
    if isinstance(min_streak, bool) or not isinstance(min_streak, int):
        raise TypeError(f"min_streak must be an int, got {type(min_streak).__name__}")
    if min_streak < 1:
        raise ValueError(f"min_streak must be at least 1, got {min_streak}")
    by_workflow: dict[str, list[ScheduledRun]] = {}
    for record in runs:
        run = _validated_run(record)
        if run is None:
            continue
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
            "| Workflow | Consecutive failures | Latest failing run | First failure |",
            "| --- | ---: | --- | --- |",
        ]
        for streak in streaks:
            lines.append(
                f"| `{streak.workflow}` | {streak.consecutive_failures} | "
                f"[{streak.latest_run_id}]({streak.latest_html_url}) | "
                f"{streak.earliest_created_at} |"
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
    except (OSError, ValueError) as error:
        print(f"::error::{error}", file=sys.stderr)
        return 2
    report = render_report(streaks, min_streak=args.min_streak, sweep=sweep)
    if args.report is not None:
        args.report.write_text(report, encoding="utf-8")
    if args.status is not None:
        args.status.write_text(
            json.dumps(
                _status_document(streaks, min_streak=args.min_streak, sweep=sweep),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        print(report)
    _append_step_summary(report)
    _emit_annotations(streaks, min_streak=args.min_streak, sweep=sweep)
    return 0


class ScheduledStreakValidationError(ValueError):
    """Typed contract violation raised on invalid detector inputs."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class WorkflowStreakResult:
    """Per-workflow consecutive scheduled failure streak summary."""

    workflow_name: str
    consecutive_failures: int
    latest_failing_run_id: int | None
    latest_failing_run_url: str | None
    first_failure_timestamp: str | None
    threshold_crossed: bool
    failing_run_urls: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _NormalizedRun:
    run_id: int
    event: str
    status: str
    conclusion: str | None
    created_at_utc: datetime
    html_url: str


def _guard_cycles_and_depth(root: Any, *, max_depth: int = MAX_CONTAINER_DEPTH) -> None:
    """Iterative cycle and nesting-depth check; prevents RecursionError."""
    stack: list[tuple[Any, int, frozenset[int]]] = [(root, 0, frozenset())]
    while stack:
        node, depth, ancestors = stack.pop()
        if depth > max_depth:
            raise ScheduledStreakValidationError(
                "CYCLIC_OR_DEEP_INPUT",
                f"Input nesting depth exceeds maximum allowed ({max_depth}).",
            )
        if isinstance(node, (str, bytes, bytearray)):
            continue
        if isinstance(node, Mapping):
            obj_id = id(node)
            if obj_id in ancestors:
                raise ScheduledStreakValidationError(
                    "CYCLIC_OR_DEEP_INPUT", "Cyclic container detected in input."
                )
            next_ancestors = ancestors | {obj_id}
            for key, value in node.items():
                stack.append((key, depth + 1, next_ancestors))
                stack.append((value, depth + 1, next_ancestors))
        elif isinstance(node, (list, tuple, set, frozenset)):
            obj_id = id(node)
            if obj_id in ancestors:
                raise ScheduledStreakValidationError(
                    "CYCLIC_OR_DEEP_INPUT", "Cyclic container detected in input."
                )
            next_ancestors = ancestors | {obj_id}
            for item in node:
                stack.append((item, depth + 1, next_ancestors))


def _validate_strict_int(
    value: Any,
    *,
    field_name: str,
    type_code: str,
    range_code: str,
    min_value: int,
    max_value: int,
) -> int:
    if isinstance(value, bool):
        raise ScheduledStreakValidationError(
            type_code, f"{field_name} must be an int, not bool."
        )
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ScheduledStreakValidationError(
                "NON_FINITE_NUMBER", f"{field_name} must be finite, got {value!r}."
            )
        raise ScheduledStreakValidationError(
            type_code, f"{field_name} must be an int, not float."
        )
    if not isinstance(value, int):
        raise ScheduledStreakValidationError(
            type_code, f"{field_name} must be an int, got {type(value).__name__}."
        )
    if value < min_value or value > max_value:
        raise ScheduledStreakValidationError(
            range_code, f"{field_name} must be in [{min_value}, {max_value}]."
        )
    return value


def _parse_iso8601_utc(raw: Any, *, now_utc: datetime) -> datetime:
    if not isinstance(raw, str) or not _ISO_8601_TZ_RE.match(raw):
        raise ScheduledStreakValidationError(
            "INVALID_TIMESTAMP",
            f"created_at must be ISO-8601 with explicit timezone, got {raw!r}.",
        )
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ScheduledStreakValidationError(
            "INVALID_TIMESTAMP",
            f"created_at is not a valid calendar timestamp: {raw!r}.",
        ) from exc
    parsed_utc = parsed.astimezone(timezone.utc)
    if parsed_utc > now_utc:
        raise ScheduledStreakValidationError(
            "FUTURE_TIMESTAMP",
            f"created_at ({parsed_utc.isoformat()}) is in the future relative to "
            f"now ({now_utc.isoformat()}).",
        )
    return parsed_utc


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_run(raw_run: Any, *, now_utc: datetime) -> _NormalizedRun:
    if not isinstance(raw_run, Mapping):
        raise ScheduledStreakValidationError(
            "INVALID_RUN_RECORD",
            f"Each run must be a mapping, got {type(raw_run).__name__}.",
        )
    missing = sorted(REQUIRED_RUN_KEYS - set(raw_run.keys()))
    if missing:
        raise ScheduledStreakValidationError(
            "MISSING_RUN_FIELD",
            f"Run record missing required key(s): {', '.join(missing)}.",
        )
    run_id = _validate_strict_int(
        raw_run["id"],
        field_name="id",
        type_code="INVALID_RUN_ID_TYPE",
        range_code="RUN_ID_OUT_OF_RANGE",
        min_value=1,
        max_value=MAX_RUN_ID,
    )
    event = raw_run["event"]
    if not isinstance(event, str) or not event.strip():
        raise ScheduledStreakValidationError(
            "INVALID_RUN_FIELD", "event must be a non-empty str."
        )
    status = raw_run["status"]
    if not isinstance(status, str) or not status.strip():
        raise ScheduledStreakValidationError(
            "INVALID_RUN_FIELD", "status must be a non-empty str."
        )
    conclusion = raw_run["conclusion"]
    if conclusion is not None:
        if not isinstance(conclusion, str) or conclusion not in ALLOWED_CONCLUSIONS:
            raise ScheduledStreakValidationError(
                "UNKNOWN_CONCLUSION", f"Unsupported run conclusion: {conclusion!r}."
            )
    html_url = raw_run["html_url"]
    if not isinstance(html_url, str) or not html_url.startswith(
        ("https://", "http://")
    ):
        raise ScheduledStreakValidationError(
            "INVALID_RUN_FIELD",
            f"html_url must be an http(s) URL string, got {html_url!r}.",
        )
    created_at_utc = _parse_iso8601_utc(raw_run["created_at"], now_utc=now_utc)
    return _NormalizedRun(
        run_id=run_id,
        event=event,
        status=status,
        conclusion=conclusion,
        created_at_utc=created_at_utc,
        html_url=html_url,
    )


def _empty_result(workflow_name: str) -> WorkflowStreakResult:
    return WorkflowStreakResult(
        workflow_name=workflow_name,
        consecutive_failures=0,
        latest_failing_run_id=None,
        latest_failing_run_url=None,
        first_failure_timestamp=None,
        threshold_crossed=False,
        failing_run_urls=(),
    )


def detect_scheduled_failure_streaks(
    runs_by_workflow: Mapping[str, Any],
    *,
    now: datetime,
    threshold: int = 2,
    workflow_states: Mapping[str, str] | None = None,
) -> tuple[WorkflowStreakResult, ...]:
    """Compute consecutive scheduled failure streaks per workflow deterministically."""
    _guard_cycles_and_depth(runs_by_workflow)
    if workflow_states is not None:
        _guard_cycles_and_depth(workflow_states)
    if not isinstance(runs_by_workflow, Mapping):
        raise ScheduledStreakValidationError(
            "INVALID_WORKFLOW_MAP",
            f"runs_by_workflow must be a mapping, got {type(runs_by_workflow).__name__}.",
        )
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ScheduledStreakValidationError(
            "INVALID_CLOCK", "now must be a timezone-aware datetime."
        )
    now_utc = now.astimezone(timezone.utc)
    validated_threshold = _validate_strict_int(
        threshold,
        field_name="threshold",
        type_code="INVALID_THRESHOLD_TYPE",
        range_code="THRESHOLD_OUT_OF_RANGE",
        min_value=1,
        max_value=MAX_THRESHOLD,
    )
    states: dict[str, str] = {}
    if workflow_states is not None:
        if not isinstance(workflow_states, Mapping):
            raise ScheduledStreakValidationError(
                "INVALID_WORKFLOW_STATES",
                "workflow_states must be a mapping when provided.",
            )
        for wf_name, state in workflow_states.items():
            if not isinstance(wf_name, str) or not wf_name.strip():
                raise ScheduledStreakValidationError(
                    "INVALID_WORKFLOW_NAME",
                    "workflow_states keys must be non-empty strings.",
                )
            if not isinstance(state, str) or state not in ALLOWED_WORKFLOW_STATES:
                raise ScheduledStreakValidationError(
                    "INVALID_WORKFLOW_STATE",
                    f"Unsupported workflow state for {wf_name!r}: {state!r}.",
                )
            states[wf_name] = state
    results: list[WorkflowStreakResult] = []
    for workflow_name in sorted(runs_by_workflow.keys()):
        if not isinstance(workflow_name, str) or not workflow_name.strip():
            raise ScheduledStreakValidationError(
                "INVALID_WORKFLOW_NAME", "Workflow names must be non-empty strings."
            )
        results.append(
            _workflow_streak_result(
                workflow_name,
                runs_by_workflow[workflow_name],
                now_utc=now_utc,
                states=states,
                threshold=validated_threshold,
            )
        )
    return tuple(results)


def _workflow_streak_result(
    workflow_name: str,
    raw_runs: Any,
    *,
    now_utc: datetime,
    states: Mapping[str, str],
    threshold: int,
) -> WorkflowStreakResult:
    """Compute one workflow's consecutive scheduled failure streak."""
    if not isinstance(raw_runs, (list, tuple)):
        raise ScheduledStreakValidationError(
            "INVALID_RUN_LIST_TYPE",
            f"Runs for {workflow_name!r} must be a list or tuple, "
            f"got {type(raw_runs).__name__}.",
        )
    if states.get(workflow_name, "active") in DISABLED_WORKFLOW_STATES:
        return _empty_result(workflow_name)
    deduped: dict[int, _NormalizedRun] = {}
    for raw_run in raw_runs:
        norm = _normalize_run(raw_run, now_utc=now_utc)
        existing = deduped.get(norm.run_id)
        if existing is not None:
            if existing != norm:
                raise ScheduledStreakValidationError(
                    "CONFLICTING_DUPLICATE_RUN_ID",
                    f"Conflicting duplicate run id {norm.run_id} "
                    f"in workflow {workflow_name!r}.",
                )
            continue
        deduped[norm.run_id] = norm
    scheduled = [r for r in deduped.values() if r.event == "schedule"]
    scheduled.sort(key=lambda r: (r.created_at_utc, r.run_id), reverse=True)
    streak: list[_NormalizedRun] = []
    for run in scheduled:
        if run.status == "completed" and run.conclusion in FAILURE_CONCLUSIONS:
            streak.append(run)
        else:
            break
    if not streak:
        return _empty_result(workflow_name)
    count = len(streak)
    return WorkflowStreakResult(
        workflow_name=workflow_name,
        consecutive_failures=count,
        latest_failing_run_id=streak[0].run_id,
        latest_failing_run_url=streak[0].html_url,
        first_failure_timestamp=_format_utc(streak[-1].created_at_utc),
        threshold_crossed=count >= threshold,
        failing_run_urls=tuple(r.html_url for r in streak),
    )


def _recomputed_alerting(
    results: tuple[WorkflowStreakResult, ...] | list[WorkflowStreakResult],
    threshold: int,
) -> list[WorkflowStreakResult]:
    """Recompute threshold_crossed from consecutive_failures; never trust the field."""
    if not isinstance(results, (list, tuple)):
        raise ScheduledStreakValidationError(
            "INVALID_RESULTS",
            "results must be a list or tuple of WorkflowStreakResult.",
        )
    _guard_cycles_and_depth(results)
    alerting: list[WorkflowStreakResult] = []
    for item in results:
        if not isinstance(item, WorkflowStreakResult):
            raise ScheduledStreakValidationError(
                "INVALID_RESULT_RECORD",
                f"Each result must be a WorkflowStreakResult, got {type(item).__name__}.",
            )
        count = _validate_strict_int(
            item.consecutive_failures,
            field_name="consecutive_failures",
            type_code="INVALID_RESULT_COUNT_TYPE",
            range_code="RESULT_COUNT_OUT_OF_RANGE",
            min_value=0,
            max_value=MAX_RUN_ID,
        )
        if count >= threshold:
            alerting.append(item)
    return sorted(alerting, key=lambda r: r.workflow_name)


def render_streak_report(
    results: tuple[WorkflowStreakResult, ...] | list[WorkflowStreakResult],
    *,
    threshold: int = 2,
) -> str:
    """Render a deterministic Markdown report; verdicts are recomputed."""
    validated_threshold = _validate_strict_int(
        threshold,
        field_name="threshold",
        type_code="INVALID_THRESHOLD_TYPE",
        range_code="THRESHOLD_OUT_OF_RANGE",
        min_value=1,
        max_value=MAX_THRESHOLD,
    )
    alerting = _recomputed_alerting(results, validated_threshold)
    lines = [
        "## Scheduled workflow failure streaks",
        "",
        f"Alert threshold: {validated_threshold} consecutive failed scheduled runs.",
        "",
    ]
    if not alerting:
        lines.append("No scheduled workflows crossed the failure streak threshold.")
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "| Workflow | Consecutive failures | Latest failing run | First failure |",
            "| --- | ---: | --- | --- |",
        ]
    )
    for item in alerting:
        latest_link = (
            f"[run {item.latest_failing_run_id}]({item.latest_failing_run_url})"
        )
        lines.append(
            f"| {item.workflow_name} | {item.consecutive_failures} | "
            f"{latest_link} | {item.first_failure_timestamp} |"
        )
    lines.extend(["", "### Failing run URLs"])
    for item in alerting:
        lines.append(f"- **{item.workflow_name}**: " + ", ".join(item.failing_run_urls))
    lines.extend(
        [
            "",
            "Filed by Scheduled Failure Watch (scripts/ci/check_scheduled_failure_streak.py).",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
