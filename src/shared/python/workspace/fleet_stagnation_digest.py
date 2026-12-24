"""Read-only fleet stagnation digest generator (#17132, band 2).

A pure function ``snapshot -> digest``: it reads no service, mutates no
input, and never reads the wall clock. Every age derives from the single
injected ``snapshot_clock``, so a run crossing midnight cannot split its own
window, and two runs over the same snapshot bytes render identical output.

Snapshot contract (this lane's answers to the spec's open questions; a
missing source is reported via ``source_errors``/``unknown`` rows, never
fabricated or folded into healthy):

- ``snapshot_clock``: ISO-8601 string with an explicit offset. Missing or
  invalid is a ``SnapshotClockError`` and makes every age ``unknown``.
- ``claims``: held claims — ``subject_id`` (str), ``holder`` (str),
  ``last_progress_at`` (ISO str | null). Absent means "no held claims".
- ``leases``: ``lease_id``, ``session_id``, ``heartbeat_at``,
  ``heartbeat_interval_hours``. The fleet exposes no readable lease
  heartbeat registry, so when this source is absent S2 degrades to S1 and
  is omitted with a named error rather than proxying liveness.
- ``lanes`` / ``eligible_issue_count``: ``lane_id`` + ``active_task_id``
  (str | null); non-negative int.
- ``queue``: ``item_id`` + ``entered_at`` / ``exited_at`` (ISO str | null);
  only events inside the trailing window count. Without history fields the
  row is ``unknown`` (point-in-time counts would masquerade as flow).
- ``prs`` (optional): ``subject_id`` + ``last_activity_at``; S5 is omitted
  entirely when absent.

Threshold provenance: S1's 24 h is confirmed against the fleet lease rule
in UpstreamDrift ``CLAUDE.md`` ("an open ``Fixes #N`` PR implicitly extends
it to 24 h"), so its basis is a fleet-rule reference; S2's 2x-interval,
S3's conjunction, S4's 7-day window and S5's 72 h stay spec proposals.
Every row carries ``threshold_basis`` so a reader can tell the two apart.

Boundary decisions pinned by tests: strict ``>`` against the threshold
(exactly-at-threshold is healthy); negative ages (future events) are
validation ``unknown``, never healthy-by-negative; duplicate subject ids
are a validation error and the subject is ``unknown`` (last-wins refused);
record fields must be scalars, so nested or self-referential values are
rejected by type without traversal and cannot hang the collector.

Collector (``_records``/``_validated_records``) -> classifier (``_s*``) ->
renderer (``render_digest``) per spec §6; the classifier performs no I/O.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

SCHEMA_VERSION = 1

ROW_FIELDS = frozenset(
    {
        "signal",
        "subject_id",
        "state",
        "last_progress_at",
        "age_hours",
        "threshold_hours",
        "threshold_basis",
        "substate",
        "metrics",
    }
)

STATE_STAGNANT = "stagnant"
STATE_HEALTHY = "healthy"
STATE_UNKNOWN = "unknown"

S1_THRESHOLD_HOURS = 24.0
S1_THRESHOLD_BASIS = (
    "fleet-rule:UD CLAUDE.md agent-lease-protocol 24 h open-lease extension"
)
S2_THRESHOLD_FACTOR = 2.0
S2_THRESHOLD_BASIS = "spec-proposal (2x heartbeat interval)"
S3_THRESHOLD_BASIS = "spec-proposal (idle-with-eligible conjunction)"
S4_LOOKBACK_HOURS = 168
S4_THRESHOLD_BASIS = "spec-proposal (7-day inflow/outflow window)"
S5_THRESHOLD_HOURS = 72.0
S5_THRESHOLD_BASIS = "spec-proposal"


class StagnationDigestError(ValueError):
    """Base error for digest contract violations."""


class SourceShapeError(StagnationDigestError):
    """A declared source is present but not a list of record dicts."""


class RecordValidationError(StagnationDigestError):
    """A snapshot record carries an out-of-contract field value."""


class SnapshotClockError(StagnationDigestError):
    """The snapshot clock is missing, naive, non-finite, or unparseable."""


def _error(errors: list, source: str, kind: str, detail: str) -> None:
    errors.append({"source": source, "error": f"{kind}: {detail}"})


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _parse_instant(value: Any) -> datetime | None:
    """Parse an ISO-8601 zoned timestamp; reject naive or non-string input."""
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        return None
    return stamp.astimezone(timezone.utc)


def _canonical(stamp: datetime) -> str:
    return stamp.isoformat()


def _age_hours(clock: datetime, stamp: datetime) -> float:
    return (clock - stamp).total_seconds() / 3600.0


def _finite_hours(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0.0 else None


@dataclass(frozen=True)
class _Timing:
    """Age evidence behind a row; all ``None`` when a row has no age."""

    last_progress_at: str | None = None
    age_hours: float | None = None
    threshold_hours: float | None = None


@dataclass(frozen=True)
class _ElapsedSpec:
    """Per-signal configuration of the shared elapsed-time pipeline."""

    signal: str
    name: str
    id_field: str
    time_field: str
    threshold_for: Callable[[dict], tuple | None]
    fallback_basis: str


def _row(
    signal: str,
    subject_id: str,
    state: str,
    *,
    timing: _Timing = _Timing(),
    threshold_basis: str,
    substate: str | None = None,
    metrics: dict | None = None,
) -> dict:
    return {
        "signal": signal,
        "subject_id": subject_id,
        "state": state,
        "last_progress_at": timing.last_progress_at,
        "age_hours": timing.age_hours,
        "threshold_hours": timing.threshold_hours,
        "threshold_basis": threshold_basis,
        "substate": substate,
        "metrics": dict(metrics or {}),
    }


def _records(source: Any, name: str, errors: list) -> list | None:
    """Return the record list; None when the source is absent or malformed."""
    if source is None:
        return None
    if not isinstance(source, list):
        _error(
            errors,
            name,
            "SourceShapeError",
            f"source must be a list of records, got {type(source).__name__}",
        )
        return None
    return source


def _validated_records(records: list, name: str, id_field: str, errors: list) -> tuple:
    """Split records into conforming records plus unknown-subject ids.

    A record that still names a valid subject but fails another field check
    keeps its row (state ``unknown``) so completeness is reported, not
    dropped. Non-scalar values are rejected by type without traversal, which
    makes cyclic payloads impossible to follow.
    """
    clean: list[dict] = []
    unknown: set[str] = set()
    for index, record in enumerate(records):
        subject = record.get(id_field) if isinstance(record, dict) else None
        named = isinstance(subject, str) and bool(subject)
        label = subject if named else f"record {index}"
        if not isinstance(record, dict):
            _error(
                errors,
                name,
                "RecordValidationError",
                f"{label}: must be a dict, got {type(record).__name__}",
            )
        elif any(not _is_scalar(value) for value in record.values()):
            _error(errors, name, "RecordValidationError", f"{label}: non-scalar field")
            if named and isinstance(subject, str):
                unknown.add(subject)
        elif not named:
            _error(
                errors,
                name,
                "RecordValidationError",
                f"record {index}: {id_field} must be a non-empty string",
            )
        else:
            clean.append(record)
    return clean, unknown


def _dedupe_ids(records: list[dict], id_field: str, name: str, errors: list) -> tuple:
    """Drop duplicated subjects to unknown status; last-wins is refused."""
    counts: dict[str, int] = {}
    for record in records:
        counts[record[id_field]] = counts.get(record[id_field], 0) + 1
    duplicates = {subject for subject, count in counts.items() if count > 1}
    for subject in sorted(duplicates):
        _error(
            errors,
            name,
            "RecordValidationError",
            f"duplicate subject id {subject!r}; last-wins is refused",
        )
    unique = [r for r in records if r[id_field] not in duplicates]
    return unique, duplicates


def _record_stamp(record: dict, time_field: str) -> tuple:
    raw = record.get(time_field)
    if raw is None:
        return None, f"{time_field} is null"
    stamp = _parse_instant(raw)
    if stamp is None:
        return None, f"{time_field} is not an ISO-8601 zoned timestamp"
    return stamp, ""


def _elapsed_rows(
    spec: _ElapsedSpec,
    records: list | None,
    clock: datetime | None,
    errors: list,
) -> list:
    """Shared S1/S2/S5 pipeline: one age computation, never duplicated."""
    if records is None:
        return []
    signal, name, id_field = spec.signal, spec.name, spec.id_field
    fallback_basis = spec.fallback_basis
    clean, unknown_subjects = _validated_records(records, name, id_field, errors)
    unique, duplicates = _dedupe_ids(clean, id_field, name, errors)
    rows = [
        _row(signal, subject, STATE_UNKNOWN, threshold_basis=fallback_basis)
        for subject in sorted(unknown_subjects | duplicates)
    ]
    for record in unique:
        subject = record[id_field]
        threshold = spec.threshold_for(record)
        if threshold is None:
            rows.append(
                _row(signal, subject, STATE_UNKNOWN, threshold_basis=fallback_basis)
            )
            continue
        threshold_hours, threshold_basis = threshold
        stamp, reason = _record_stamp(record, spec.time_field)
        if stamp is None:
            if clock is not None:
                _error(errors, name, "RecordValidationError", f"{subject}: {reason}")
            rows.append(
                _row(
                    signal,
                    subject,
                    STATE_UNKNOWN,
                    timing=_Timing(threshold_hours=threshold_hours),
                    threshold_basis=threshold_basis,
                )
            )
            continue
        age = None if clock is None else _age_hours(clock, stamp)
        if age is not None and age < 0.0:
            _error(errors, name, "RecordValidationError", f"{subject}: future event")
            age = None
        state = (
            STATE_UNKNOWN
            if age is None
            else (STATE_STAGNANT if age > threshold_hours else STATE_HEALTHY)
        )
        rows.append(
            _row(
                signal,
                subject,
                state,
                timing=_Timing(_canonical(stamp), age, threshold_hours),
                threshold_basis=threshold_basis,
            )
        )
    return rows


def _s1_rows(snapshot: dict, clock: datetime | None, errors: list) -> list:
    spec = _ElapsedSpec(
        "S1",
        "claims",
        "subject_id",
        "last_progress_at",
        lambda _record: (S1_THRESHOLD_HOURS, S1_THRESHOLD_BASIS),
        S1_THRESHOLD_BASIS,
    )
    records = _records(snapshot.get("claims"), "claims", errors)
    return _elapsed_rows(spec, records, clock, errors)


def _s2_rows(snapshot: dict, clock: datetime | None, errors: list) -> list:
    if "leases" not in snapshot:
        _error(
            errors,
            "leases",
            "SourceShapeError",
            "no lease-heartbeat registry in snapshot; S2 degrades to S1 and "
            "is omitted rather than fabricated",
        )
        return []
    records = _records(snapshot.get("leases"), "leases", errors)
    spec = _ElapsedSpec(
        "S2",
        "leases",
        "lease_id",
        "heartbeat_at",
        lambda record: _s2_threshold(record, errors),
        S2_THRESHOLD_BASIS,
    )
    return _elapsed_rows(spec, records, clock, errors)


def _s2_threshold(record: dict, errors: list) -> tuple | None:
    interval = _finite_hours(record.get("heartbeat_interval_hours"))
    if interval is None:
        _error(
            errors,
            "leases",
            "RecordValidationError",
            f"{record.get('lease_id')}: heartbeat_interval_hours must be a "
            "positive finite number (bool/NaN/inf rejected)",
        )
        return None
    return S2_THRESHOLD_FACTOR * interval, S2_THRESHOLD_BASIS


def _s3_row(snapshot: dict, errors: list) -> dict:
    subject = "lane-capacity"
    basis = S3_THRESHOLD_BASIS
    lanes = _records(snapshot.get("lanes"), "lanes", errors)
    eligible = snapshot.get("eligible_issue_count")
    if lanes is None or eligible is None:
        return _row("S3", subject, STATE_UNKNOWN, threshold_basis=basis)
    clean, _unknown = _validated_records(lanes, "lanes", "lane_id", errors)
    if isinstance(eligible, bool) or not isinstance(eligible, int) or eligible < 0:
        _error(
            errors,
            "eligible_issue_count",
            "RecordValidationError",
            f"eligible count must be a non-negative int (bool rejected, got "
            f"{type(eligible).__name__})",
        )
        return _row("S3", subject, STATE_UNKNOWN, threshold_basis=basis)
    if any(
        record.get("active_task_id") is not None
        and not isinstance(record.get("active_task_id"), str)
        for record in clean
    ):
        _error(
            errors,
            "lanes",
            "RecordValidationError",
            "active_task_id must be a string or null (bool rejected)",
        )
        return _row("S3", subject, STATE_UNKNOWN, threshold_basis=basis)
    idle = sum(1 for record in clean if record.get("active_task_id") is None)
    metrics = {"idle_slots": idle, "eligible_issues": eligible}
    if idle > 0 and eligible > 0:
        return _row(
            "S3",
            subject,
            STATE_STAGNANT,
            threshold_basis=basis,
            substate="idle-with-eligible-work",
            metrics=metrics,
        )
    substate = "idle" if idle > 0 else ("saturated" if eligible > 0 else "fully-loaded")
    return _row(
        "S3",
        subject,
        STATE_HEALTHY,
        threshold_basis=basis,
        substate=substate,
        metrics=metrics,
    )


def _s4_row(snapshot: dict, clock: datetime | None, errors: list) -> dict:
    subject = "queue"
    basis = S4_THRESHOLD_BASIS
    queue = _records(snapshot.get("queue"), "queue", errors)
    if queue is None or clock is None:
        return _row("S4", subject, STATE_UNKNOWN, threshold_basis=basis)
    clean, _unknown = _validated_records(queue, "queue", "item_id", errors)
    window_start = clock - timedelta(hours=S4_LOOKBACK_HOURS)
    inflow = outflow = 0
    history_seen = False
    for record in clean:
        entered = _parse_instant(record.get("entered_at"))
        exited = _parse_instant(record.get("exited_at"))
        if entered is None and exited is None:
            _error(
                errors,
                "queue",
                "RecordValidationError",
                f"{record['item_id']}: no window history fields",
            )
            continue
        history_seen = True
        if entered is not None and window_start <= entered <= clock:
            inflow += 1
        if exited is not None and window_start <= exited <= clock:
            outflow += 1
    if not history_seen:
        return _row("S4", subject, STATE_UNKNOWN, threshold_basis=basis)
    metrics = {"inflow": inflow, "outflow": outflow}
    if inflow == 0 and outflow == 0:
        return _row(
            "S4",
            subject,
            STATE_STAGNANT,
            threshold_basis=basis,
            substate="frozen",
            metrics=metrics,
        )
    if inflow > outflow:
        substate = "growing"
    elif outflow > 0 and inflow == 0:
        substate = "draining"
    else:
        substate = "steady"
    return _row(
        "S4",
        subject,
        STATE_HEALTHY,
        threshold_basis=basis,
        substate=substate,
        metrics=metrics,
    )


def _s5_rows(snapshot: dict, clock: datetime | None, errors: list) -> list:
    records = _records(snapshot.get("prs"), "prs", errors)
    if records is None:
        return []
    spec = _ElapsedSpec(
        "S5",
        "prs",
        "subject_id",
        "last_activity_at",
        lambda _record: (S5_THRESHOLD_HOURS, S5_THRESHOLD_BASIS),
        S5_THRESHOLD_BASIS,
    )
    return _elapsed_rows(spec, records, clock, errors)


def generate_digest(snapshot: Any) -> dict:
    """Classify a stagnation snapshot into a schema_version-1 digest dict.

    Preconditions: ``snapshot`` is a dict; every declared source is either
    a list of scalar-field records or absent — a missing source is an input
    state, not a crash. Postconditions: one row (or a named omission) per
    in-scope subject, summary counts equal the row counts, every stagnant
    row is recomputable from ``generated_at``/``last_progress_at``/
    ``threshold_hours``, and no input object is mutated.
    """
    if not isinstance(snapshot, dict):
        raise StagnationDigestError(
            f"snapshot must be a dict, got {type(snapshot).__name__}"
        )
    errors: list = []
    clock = _parse_instant(snapshot.get("snapshot_clock"))
    if clock is None:
        _error(
            errors,
            "snapshot_clock",
            "SnapshotClockError",
            "clock must be an ISO-8601 string with an explicit offset",
        )
    rows: list = []
    rows.extend(_s1_rows(snapshot, clock, errors))
    rows.extend(_s2_rows(snapshot, clock, errors))
    rows.append(_s3_row(snapshot, errors))
    rows.append(_s4_row(snapshot, clock, errors))
    rows.extend(_s5_rows(snapshot, clock, errors))
    rows.sort(key=lambda row: (row["signal"], row["subject_id"]))
    summary = {
        STATE_STAGNANT: sum(1 for r in rows if r["state"] == STATE_STAGNANT),
        STATE_HEALTHY: sum(1 for r in rows if r["state"] == STATE_HEALTHY),
        STATE_UNKNOWN: sum(1 for r in rows if r["state"] == STATE_UNKNOWN),
    }
    stamp = _canonical(clock) if clock is not None else None
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": stamp,
        "window": {"evaluated_at": stamp, "lookback_hours": S4_LOOKBACK_HOURS},
        "signals": rows,
        "summary": summary,
        "source_errors": errors,
    }


def render_digest(digest: dict) -> str:
    """Serialise a digest deterministically: sorted keys, fixed separators.

    Rows are already ordered by (signal, subject_id); output bytes depend
    only on the snapshot because the timestamp field is the snapshot's own
    clock, never wall-clock "now".
    """
    if not isinstance(digest, dict):
        raise StagnationDigestError(
            f"digest must be a dict, got {type(digest).__name__}"
        )
    return json.dumps(digest, sort_keys=True, separators=(",", ":"))


_ELAPSED_SIGNALS = frozenset({"S1", "S2", "S5"})
_CANONICAL_ELAPSED_THRESHOLDS = {
    "S1": S1_THRESHOLD_HOURS,
    "S5": S5_THRESHOLD_HOURS,
}
_VERIFY_REL_TOL = 1e-9


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _as_count(value: Any) -> int | None:
    return value if _is_count(value) else None


def _hours_match(claimed: float, recomputed: float) -> bool:
    """Relative hour comparison scaled by the larger magnitude (never bare abs)."""
    scale = max(abs(claimed), abs(recomputed), 1.0)
    return abs(claimed - recomputed) <= _VERIFY_REL_TOL * scale


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _verify_elapsed_row(row: dict, clock: datetime | None, problems: list) -> None:
    label = f"{row.get('signal')}:{row.get('subject_id')}"
    state = row.get("state")
    age = row.get("age_hours")
    threshold = row.get("threshold_hours")
    stamp = _parse_instant(row.get("last_progress_at"))
    recomputed = None if stamp is None or clock is None else _age_hours(clock, stamp)
    if state == STATE_UNKNOWN:
        if age is not None:
            problems.append(f"{label}: unknown row carries fabricated age_hours")
            return
        if recomputed is not None and recomputed >= 0.0:
            problems.append(
                f"{label}: unknown state does not recompute from timestamps"
            )
        return
    if state not in (STATE_STAGNANT, STATE_HEALTHY):
        problems.append(f"{label}: state must be stagnant, healthy, or unknown")
        return
    threshold_value = _finite_number(threshold)
    if threshold_value is None:
        problems.append(f"{label}: threshold_hours must be a finite number")
        return
    if threshold_value <= 0.0:
        problems.append(f"{label}: threshold_hours must be positive and finite")
        return
    signal = row.get("signal")
    canonical = (
        _CANONICAL_ELAPSED_THRESHOLDS.get(signal) if isinstance(signal, str) else None
    )
    if canonical is not None and not _hours_match(threshold_value, canonical):
        problems.append(
            f"{label}: threshold_hours {threshold!r} does not match "
            f"canonical {canonical!r}"
        )
        return
    if stamp is None or clock is None or recomputed is None:
        problems.append(f"{label}: verdict row lacks a recomputable timestamp")
        return
    if recomputed < 0.0:
        problems.append(
            f"{label}: future event must recompute as unknown, not {state!r}"
        )
        return
    age_value = _finite_number(age)
    if age_value is None:
        problems.append(f"{label}: age_hours must be a finite number")
        return
    if not _hours_match(age_value, recomputed):
        problems.append(
            f"{label}: age_hours {age!r} does not recompute from timestamps"
        )
        return
    expected = STATE_STAGNANT if recomputed > threshold_value else STATE_HEALTHY
    if state != expected:
        problems.append(
            f"{label}: state {state!r} does not recompute (expected {expected!r})"
        )


def _verify_s3_row(row: dict, problems: list) -> None:
    label = f"S3:{row.get('subject_id')}"
    state = row.get("state")
    metrics = row.get("metrics")
    if not isinstance(metrics, dict):
        problems.append(f"{label}: metrics must be a dict")
        return
    idle = _as_count(metrics.get("idle_slots"))
    eligible = _as_count(metrics.get("eligible_issues"))
    recomputable = idle is not None and eligible is not None
    if state == STATE_UNKNOWN:
        if recomputable:
            problems.append(f"{label}: unknown state does not recompute from metrics")
        return
    if idle is None or eligible is None:
        problems.append(
            f"{label}: idle_slots and eligible_issues must be non-negative "
            "ints (bool rejected)"
        )
        return
    expected = STATE_STAGNANT if idle > 0 and eligible > 0 else STATE_HEALTHY
    if state != expected:
        problems.append(
            f"{label}: state {state!r} does not recompute (expected {expected!r})"
        )


def _verify_s4_row(row: dict, problems: list) -> None:
    label = f"S4:{row.get('subject_id')}"
    state = row.get("state")
    metrics = row.get("metrics")
    if not isinstance(metrics, dict):
        problems.append(f"{label}: metrics must be a dict")
        return
    inflow = _as_count(metrics.get("inflow"))
    outflow = _as_count(metrics.get("outflow"))
    recomputable = inflow is not None and outflow is not None
    if state == STATE_UNKNOWN:
        if recomputable:
            problems.append(f"{label}: unknown state does not recompute from metrics")
        return
    if inflow is None or outflow is None:
        problems.append(
            f"{label}: inflow and outflow must be non-negative ints (bool rejected)"
        )
        return
    expected = STATE_STAGNANT if inflow == 0 and outflow == 0 else STATE_HEALTHY
    if state != expected:
        problems.append(
            f"{label}: state {state!r} does not recompute (expected {expected!r})"
        )


def verify_digest(digest: Any) -> list:
    """Recompute a digest's verdicts and counts; return named discrepancies.

    An empty list means the digest is internally consistent: every
    elapsed-signal (S1/S2/S5) verdict recomputes from ``generated_at``,
    ``last_progress_at``, and ``threshold_hours`` (relative tolerance
    1e-9, scaled by magnitude), S1/S5 thresholds match the canonical
    constants, future events stay ``unknown``, S3/S4 verdicts recompute
    from row metrics, unknown rows carry no fabricated age, rows are
    sorted and unique, and the summary counts re-derive from the rows.
    A forged record — flipped state, invented age, NaN threshold,
    inflated summary, hidden stagnation — yields discrepancy strings
    naming the subject instead of being trusted. Preconditions: ``digest`` is a dict (else
    ``StagnationDigestError``); all other malformed content is reported,
    never raised. The digest is not mutated.
    """
    if not isinstance(digest, dict):
        raise StagnationDigestError(
            f"digest must be a dict, got {type(digest).__name__}"
        )
    problems: list = []
    if digest.get("schema_version") != SCHEMA_VERSION:
        problems.append(
            f"schema_version must be {SCHEMA_VERSION}, got {digest.get('schema_version')!r}"
        )
    clock = _parse_instant(digest.get("generated_at"))
    rows = digest.get("signals")
    if not isinstance(rows, list):
        return [*problems, "signals must be a list of rows"]
    keys: list = []
    seen: set = set()
    counts = {STATE_STAGNANT: 0, STATE_HEALTHY: 0, STATE_UNKNOWN: 0}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            problems.append(f"row {index}: must be a dict")
            continue
        if set(row) != ROW_FIELDS:
            problems.append(f"row {index}: fields do not match ROW_FIELDS")
            continue
        key = (row.get("signal"), row.get("subject_id"))
        keys.append(key)
        if key in seen:
            problems.append(f"{key[0]}:{key[1]}: duplicate row")
        seen.add(key)
        if row.get("state") in counts:
            counts[row["state"]] += 1
        else:
            problems.append(f"{key[0]}:{key[1]}: unknown state {row.get('state')!r}")
        signal = row.get("signal")
        if signal in _ELAPSED_SIGNALS:
            _verify_elapsed_row(row, clock, problems)
        elif signal == "S3":
            _verify_s3_row(row, problems)
        elif signal == "S4":
            _verify_s4_row(row, problems)
    if keys != sorted(keys, key=lambda item: (str(item[0]), str(item[1]))):
        problems.append("signals are not sorted by (signal, subject_id)")
    summary = digest.get("summary")
    if not isinstance(summary, dict) or any(
        not _is_count(summary.get(name)) or summary.get(name) != counts[name]
        for name in counts
    ):
        problems.append(
            f"summary counts {summary!r} do not recompute from rows {counts!r}"
        )
    return problems
