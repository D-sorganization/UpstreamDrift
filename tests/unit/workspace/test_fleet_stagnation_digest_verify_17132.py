"""Verifier tests for the fleet stagnation digest (#17132 slice).

The verifier recomputes every elapsed-signal verdict from the digest's
own ``generated_at``/``last_progress_at``/``threshold_hours`` fields and
re-derives the summary counts, so a forged row (flipped state, invented
age, inflated summary) is reported as a named discrepancy instead of
being trusted. Expected ages are hand-computed from fixture arithmetic.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone

import pytest

from src.shared.python.workspace.fleet_stagnation_digest import (
    StagnationDigestError,
    generate_digest,
    verify_digest,
)

pytestmark = pytest.mark.unit

CLOCK = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


def iso(moment: datetime) -> str:
    return moment.isoformat()


def genuine_digest() -> dict:
    return generate_digest(
        {
            "snapshot_clock": iso(CLOCK),
            "claims": [
                {
                    "subject_id": "issue:#1",
                    "holder": "codex",
                    "last_progress_at": iso(CLOCK - timedelta(hours=25)),
                },
                {
                    "subject_id": "issue:#2",
                    "holder": "codex",
                    "last_progress_at": iso(CLOCK - timedelta(hours=1)),
                },
                {"subject_id": "issue:#3", "holder": "codex", "last_progress_at": None},
                {
                    "subject_id": "issue:#4",
                    "holder": "codex",
                    "last_progress_at": iso(CLOCK + timedelta(hours=2)),
                },
            ],
            "lanes": [{"lane_id": "lane-a", "active_task_id": None}],
            "eligible_issue_count": 2,
            "queue": [{"item_id": "q1", "entered_at": iso(CLOCK), "exited_at": None}],
            "prs": [
                {
                    "subject_id": "pr:#9",
                    "last_activity_at": iso(CLOCK - timedelta(hours=80)),
                }
            ],
        }
    )


def _recount_summary(digest: dict) -> None:
    counts = {"stagnant": 0, "healthy": 0, "unknown": 0}
    for row in digest["signals"]:
        if row.get("state") in counts:
            counts[row["state"]] += 1
    digest["summary"] = counts


def test_genuine_digest_verifies_clean():
    assert verify_digest(genuine_digest()) == []


def test_forged_state_flip_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    assert row["state"] == "stagnant"  # 25 h > 24 h threshold, hand-computed
    row["state"] = "healthy"
    problems = verify_digest(forged)
    assert any("issue:#1" in p and "state" in p for p in problems)


def test_forged_age_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#2")
    row["age_hours"] = 999.0  # hand-recomputed age is 1.0 h
    problems = verify_digest(forged)
    assert any("issue:#2" in p and "age_hours" in p for p in problems)


def test_forged_unknown_with_fabricated_age_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#3")
    assert row["state"] == "unknown" and row["age_hours"] is None
    row["age_hours"] = 0.0
    problems = verify_digest(forged)
    assert any("issue:#3" in p for p in problems)


def test_forged_summary_count_is_detected():
    forged = genuine_digest()
    forged["summary"]["healthy"] += 1
    problems = verify_digest(forged)
    assert any("summary" in p for p in problems)


def test_forged_nan_threshold_is_detected_not_healthy():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    row["threshold_hours"] = float("nan")
    problems = verify_digest(forged)
    assert any("issue:#1" in p for p in problems)


def test_verify_rejects_non_dict_and_bool_counts():
    with pytest.raises(StagnationDigestError):
        verify_digest(["not", "a", "dict"])  # type: ignore[arg-type]
    forged = genuine_digest()
    forged["summary"]["stagnant"] = True  # bool is not a count
    assert any("summary" in p for p in verify_digest(forged))


def test_verify_does_not_mutate_digest():
    digest = genuine_digest()
    before = copy.deepcopy(digest)
    verify_digest(digest)
    assert digest == before


def test_forged_unknown_hiding_recomputable_stagnation_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    assert row["state"] == "stagnant"
    row["state"] = "unknown"
    row["age_hours"] = None
    _recount_summary(forged)
    problems = verify_digest(forged)
    assert any("issue:#1" in p for p in problems)


def test_future_event_marked_healthy_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#4")
    assert row["state"] == "unknown" and row["age_hours"] is None
    row["state"] = "healthy"
    row["age_hours"] = -2.0  # hand-computed: event is 2 h after the clock
    _recount_summary(forged)
    problems = verify_digest(forged)
    assert any("issue:#4" in p for p in problems)


def test_forged_s3_state_flip_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["signal"] == "S3")
    assert row["state"] == "stagnant"
    assert row["metrics"] == {"idle_slots": 1, "eligible_issues": 2}
    row["state"] = "healthy"
    _recount_summary(forged)
    problems = verify_digest(forged)
    assert any("S3" in p and "state" in p for p in problems)


def test_forged_s4_frozen_marked_healthy_is_detected():
    digest = generate_digest(
        {
            "snapshot_clock": iso(CLOCK),
            "claims": [],
            "lanes": [{"lane_id": "lane-a", "active_task_id": "issue:#1"}],
            "eligible_issue_count": 0,
            "queue": [
                {
                    "item_id": "q-old",
                    "entered_at": iso(CLOCK - timedelta(hours=200)),
                    "exited_at": iso(CLOCK - timedelta(hours=200)),
                }
            ],
        }
    )
    assert verify_digest(digest) == []
    row = next(r for r in digest["signals"] if r["signal"] == "S4")
    assert row["state"] == "stagnant" and row["substate"] == "frozen"
    row["state"] = "healthy"
    _recount_summary(digest)
    problems = verify_digest(digest)
    assert any("S4" in p and "state" in p for p in problems)


def test_inflated_s1_threshold_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    row["threshold_hours"] = 1000.0
    row["state"] = "healthy"
    _recount_summary(forged)
    problems = verify_digest(forged)
    assert any("issue:#1" in p and "threshold" in p for p in problems)


def test_verify_rejects_bool_inf_and_wrong_type_ages():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#2")
    row["age_hours"] = True
    assert any("issue:#2" in p for p in verify_digest(forged))

    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#2")
    row["age_hours"] = float("inf")
    assert any("issue:#2" in p for p in verify_digest(forged))

    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#2")
    row["age_hours"] = "1.0"
    assert any("issue:#2" in p for p in verify_digest(forged))

    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    row["threshold_hours"] = True
    assert any("issue:#1" in p for p in verify_digest(forged))

    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    row["threshold_hours"] = float("inf")
    assert any("issue:#1" in p for p in verify_digest(forged))

    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    row["threshold_hours"] = -24.0
    assert any("issue:#1" in p for p in verify_digest(forged))


def test_s3_bool_metric_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["signal"] == "S3")
    row["metrics"]["idle_slots"] = True
    problems = verify_digest(forged)
    assert any("S3" in p for p in problems)
