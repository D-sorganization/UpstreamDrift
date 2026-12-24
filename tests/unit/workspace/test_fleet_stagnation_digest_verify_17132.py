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
            ],
            "lanes": [{"lane_id": "lane-a", "active_task_id": None}],
            "eligible_issue_count": 2,
            "queue": [{"item_id": "q1", "entered_at": iso(CLOCK), "exited_at": None}],
        }
    )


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


@pytest.mark.parametrize("signal", ["S1", "S5"])
def test_forged_threshold_is_detected(signal):
    forged = generate_digest(
        {
            "snapshot_clock": iso(CLOCK),
            "claims": [],
            "prs": [],
            ("claims" if signal == "S1" else "prs"): [
                {
                    "subject_id": "item:#1",
                    "last_progress_at": iso(CLOCK - timedelta(hours=100)),
                    "last_activity_at": iso(CLOCK - timedelta(hours=100)),
                }
            ],
        }
    )
    row = next(r for r in forged["signals"] if r["subject_id"] == "item:#1")
    assert row["state"] == "stagnant"
    row["threshold_hours"] = 1000.0
    row["state"] = "healthy"
    forged["summary"]["stagnant"] -= 1
    forged["summary"]["healthy"] += 1
    problems = verify_digest(forged)
    assert any(f"{signal}:item:#1" in p and "threshold_hours" in p for p in problems)


@pytest.mark.parametrize("field", ["subject_id", "signal", "state"])
def test_unhashable_row_field_is_reported_not_raised(field):
    forged = genuine_digest()
    forged["signals"][0][field] = ["forged"]
    problems = verify_digest(forged)
    assert any("row 0" in p and "string" in p for p in problems)


@pytest.mark.parametrize("field", ["threshold_hours", "age_hours"])
@pytest.mark.parametrize(
    "huge", [10**400, 10**5000], ids=["float-overflow", "repr-limit"]
)
def test_oversized_number_is_reported_not_raised(field, huge):
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    row[field] = huge
    assert any("issue:#1" in p and field in p for p in verify_digest(forged))


def test_forged_unknown_row_threshold_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#3")
    assert row["state"] == "unknown"
    row["threshold_hours"] = 9999.0  # S1 rows carry the 24.0 h constant
    problems = verify_digest(forged)
    assert any("issue:#3" in p and "threshold_hours" in p for p in problems)


def test_oversized_header_values_are_reported_not_raised():
    forged = genuine_digest()
    forged["schema_version"] = 10**5000
    forged["summary"]["healthy"] = 10**5000
    forged["generated_at"] = "0001-01-01T00:00:00+01:00"
    problems = verify_digest(forged)
    assert any("schema_version" in p for p in problems)
    assert any("summary" in p for p in problems)


def test_stagnant_downgraded_to_unknown_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    assert row["state"] == "stagnant"
    row["state"] = "unknown"
    row["age_hours"] = None
    forged["summary"]["stagnant"] -= 1
    forged["summary"]["unknown"] += 1
    problems = verify_digest(forged)
    assert any("S1:issue:#1" in p and "unknown" in p for p in problems)


def test_null_generated_at_all_unknown_is_detected():
    forged = genuine_digest()
    forged["generated_at"] = None
    for row in forged["signals"]:
        if row["signal"] == "S1":
            row["state"] = "unknown"
            row["age_hours"] = None
    forged["summary"]["stagnant"] = 1  # only the S3 row remains stagnant
    forged["summary"]["unknown"] = 3
    problems = verify_digest(forged)
    assert any("generated_at" in p for p in problems)


def test_future_event_forged_to_healthy_is_detected():
    forged = generate_digest(
        {
            "snapshot_clock": iso(CLOCK),
            "claims": [
                {
                    "subject_id": "issue:#4",
                    "last_progress_at": iso(CLOCK + timedelta(hours=1)),
                }
            ],
        }
    )
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#4")
    assert row["state"] == "unknown" and row["age_hours"] is None
    row["state"] = "healthy"
    row["age_hours"] = -1.0
    forged["summary"]["unknown"] -= 1
    forged["summary"]["healthy"] += 1
    problems = verify_digest(forged)
    assert any("issue:#4" in p and "future" in p for p in problems)


def test_bool_schema_version_is_detected():
    forged = genuine_digest()
    forged["schema_version"] = True  # bool is not an int version
    problems = verify_digest(forged)
    assert any("schema_version" in p for p in problems)


def test_unknown_signal_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    row["signal"] = "XX"
    row["state"] = "healthy"
    row["age_hours"] = 0.0
    forged["summary"]["stagnant"] -= 1
    forged["summary"]["healthy"] += 1
    forged["signals"].sort(key=lambda r: (r["signal"], r["subject_id"]))
    problems = verify_digest(forged)
    assert any("XX" in p and "signal" in p for p in problems)


def test_elapsed_row_relabelled_to_s3_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    row["signal"] = "S3"  # S3's only genuine subject is "lane-capacity"
    row["state"] = "healthy"
    forged["summary"]["stagnant"] -= 1
    forged["summary"]["healthy"] += 1
    forged["signals"].sort(key=lambda r: (r["signal"], r["subject_id"]))
    problems = verify_digest(forged)
    assert any("issue:#1" in p and "S3" in p for p in problems)


def test_genuine_future_event_unknown_row_verifies_clean():
    digest = generate_digest(
        {
            "snapshot_clock": iso(CLOCK),
            "claims": [
                {
                    "subject_id": "issue:#4",
                    "last_progress_at": iso(CLOCK + timedelta(hours=1)),
                }
            ],
        }
    )
    row = next(r for r in digest["signals"] if r["subject_id"] == "issue:#4")
    assert row["state"] == "unknown" and row["last_progress_at"] is not None
    assert verify_digest(digest) == []


def test_elapsed_row_relabelled_onto_s3_row_is_reported_as_duplicate():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    assert row["state"] == "stagnant"
    row["signal"] = "S3"
    row["subject_id"] = "lane-capacity"  # passes the fixed-subject guard
    row["state"] = "healthy"
    forged["summary"]["stagnant"] -= 1
    forged["summary"]["healthy"] += 1
    forged["signals"].sort(key=lambda r: (r["signal"], r["subject_id"]))
    problems = verify_digest(forged)
    assert any("lane-capacity" in p and "duplicate" in p for p in problems)


def test_verdict_row_with_nulled_timestamp_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    assert row["state"] == "stagnant"
    row["state"] = "healthy"
    row["age_hours"] = None
    row["last_progress_at"] = None  # generated_at stays valid
    forged["summary"]["stagnant"] -= 1
    forged["summary"]["healthy"] += 1
    problems = verify_digest(forged)
    assert any("issue:#1" in p and "timestamp" in p for p in problems)


def test_signals_not_a_list_is_detected():
    forged = genuine_digest()
    forged["signals"] = {r["subject_id"]: r for r in forged["signals"]}
    assert verify_digest(forged) == ["signals must be a list of rows"]


def test_non_dict_row_is_detected():
    forged = genuine_digest()
    row = forged["signals"][0]
    assert row["state"] == "stagnant"
    forged["signals"][0] = list(row.values())  # same evidence, no field names
    forged["summary"]["stagnant"] -= 1
    assert verify_digest(forged) == ["row 0: must be a dict"]


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_row_with_wrong_fields_is_detected(change):
    forged = genuine_digest()
    row = forged["signals"][0]
    assert row["state"] == "stagnant"
    if change == "missing":
        del row["last_progress_at"]
    else:
        row["note"] = "forged"
    forged["summary"]["stagnant"] -= 1  # a malformed row is not counted
    assert verify_digest(forged) == ["row 0: fields do not match ROW_FIELDS"]


def test_unrecognised_state_on_s3_row_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["signal"] == "S3")
    assert row["state"] == "stagnant"
    row["state"] = "paused"  # S3 verdicts are not recomputed, so only this guard
    forged["summary"]["stagnant"] -= 1
    assert verify_digest(forged) == ["S3:lane-capacity: unknown state 'paused'"]


def test_unrecognised_state_on_elapsed_row_is_detected():
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#1")
    assert row["state"] == "stagnant"
    row["state"] = "paused"
    forged["summary"]["stagnant"] -= 1
    expected = "S1:issue:#1: state must be stagnant, healthy, or unknown"
    assert expected in verify_digest(forged)


def test_unsorted_rows_are_detected():
    forged = genuine_digest()
    forged["signals"].reverse()
    assert verify_digest(forged) == ["signals are not sorted by (signal, subject_id)"]


@pytest.mark.parametrize("threshold", [float("nan"), True], ids=["nan", "bool"])
def test_invalid_threshold_on_unknown_row_is_detected(threshold):
    forged = genuine_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#3")
    assert row["state"] == "unknown"
    row["threshold_hours"] = threshold
    assert verify_digest(forged) == [
        "S1:issue:#3: threshold_hours must be positive and finite"
    ]


def _s6_digest() -> dict:
    return generate_digest(
        {
            "snapshot_clock": iso(CLOCK),
            "in_flight_issues": [
                {"subject_id": "issue:#17211", "has_devlog_entry": False},
                {"subject_id": "issue:#17132", "has_devlog_entry": True},
                {"subject_id": "issue:#9", "has_devlog_entry": 1},
            ],
        }
    )


def test_s6_genuine_digest_verifies_clean():
    assert verify_digest(_s6_digest()) == []


def test_s6_forged_state_flip_is_detected():
    forged = _s6_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#17211")
    assert row["state"] == "stagnant"
    row["state"] = "healthy"
    forged["summary"]["stagnant"] -= 1
    forged["summary"]["healthy"] += 1
    assert any("issue:#17211" in p and "state" in p for p in verify_digest(forged))


def test_s6_forged_non_bool_flag_is_detected():
    forged = _s6_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#17132")
    row["metrics"]["has_devlog_entry"] = 1
    assert any(
        "issue:#17132" in p and "has_devlog_entry" in p for p in verify_digest(forged)
    )


def test_s6_forged_unknown_with_flag_is_detected():
    forged = _s6_digest()
    row = next(r for r in forged["signals"] if r["subject_id"] == "issue:#9")
    assert row["state"] == "unknown"
    row["metrics"]["has_devlog_entry"] = True
    assert any("issue:#9" in p for p in verify_digest(forged))
