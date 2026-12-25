"""Failing-first tests for the read-only fleet stagnation digest (#17132).

Each test pins one rule from the band-2 spec
(UpstreamDrift-17132-12231313.md §4/§5). Expected ages are computed from
fixture arithmetic directly — never from a production helper — so a shared
bug cannot cancel out (spec §6 duplication rule).
"""

from __future__ import annotations

import copy
import math
from datetime import datetime, timedelta, timezone

import pytest

from src.shared.python.workspace.fleet_stagnation_digest import (
    ROW_FIELDS,
    SCHEMA_VERSION,
    generate_digest,
    render_digest,
)

pytestmark = pytest.mark.unit

CLOCK = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


def iso(moment: datetime) -> str:
    return moment.isoformat()


def snapshot(**overrides):
    base = {"snapshot_clock": iso(CLOCK)}
    base.update(overrides)
    return base


def rows_of(digest: dict, signal: str) -> list[dict]:
    return [row for row in digest["signals"] if row["signal"] == signal]


def errors_of(digest: dict, source: str) -> list[dict]:
    return [err for err in digest["source_errors"] if err["source"] == source]


def test_t1_s1_held_claim_quiet_past_threshold_is_stagnant():
    """25 h without progress on a held claim is stagnant (24 h fleet-rule TTL).

    Provenance (spec W3): the 24 h threshold is confirmed against the fleet
    lease rule in UpstreamDrift CLAUDE.md ("an open Fixes PR extends the
    lease to 24 h"), so threshold_basis must be a fleet-rule reference, not
    a spec proposal.
    """
    digest = generate_digest(
        snapshot(
            claims=[
                {
                    "subject_id": "issue:#1",
                    "holder": "codex",
                    "last_progress_at": iso(CLOCK - timedelta(hours=25)),
                }
            ]
        )
    )
    (row,) = rows_of(digest, "S1")
    assert row["state"] == "stagnant"
    assert row["subject_id"] == "issue:#1"
    assert row["threshold_hours"] == 24.0
    assert row["threshold_basis"].startswith("fleet-rule:")
    assert row["age_hours"] == pytest.approx(25.0, abs=1e-9)


def test_t2_s1_held_claim_at_threshold_boundary_is_healthy():
    """Boundary pinned to strict `>`: exactly 24.0 h is healthy.

    Chosen because a claim reviewed once per fleet day should not flag the
    reviewer; the rule is pinned by this test, not by float accident.
    """
    digest = generate_digest(
        snapshot(
            claims=[
                {
                    "subject_id": "issue:#1",
                    "holder": "codex",
                    "last_progress_at": iso(CLOCK - timedelta(hours=24)),
                }
            ]
        )
    )
    (row,) = rows_of(digest, "S1")
    assert row["state"] == "healthy"


def test_t3_s2_lease_without_heartbeat_is_orphaned():
    interval = 1.0
    digest = generate_digest(
        snapshot(
            leases=[
                {
                    "lease_id": "L1",
                    "session_id": "s1",
                    "heartbeat_at": iso(CLOCK - timedelta(hours=3)),
                    "heartbeat_interval_hours": interval,
                },
                {
                    "lease_id": "L2",
                    "session_id": "s2",
                    "heartbeat_at": iso(CLOCK - timedelta(hours=1)),
                    "heartbeat_interval_hours": interval,
                },
            ]
        )
    )
    by_id = {row["subject_id"]: row for row in rows_of(digest, "S2")}
    assert by_id["L1"]["state"] == "stagnant"
    assert by_id["L2"]["state"] == "healthy"
    assert by_id["L1"]["threshold_hours"] == pytest.approx(2.0)


def test_t3b_s2_signal_omitted_when_no_heartbeat_source():
    """No lease registry in the snapshot ⇒ S2 is omitted with a named error,
    never fabricated from other sources (spec §1 S2 degradation rule)."""
    digest = generate_digest(snapshot(claims=[]))
    assert rows_of(digest, "S2") == []
    (err,) = errors_of(digest, "leases")
    assert err["error"].startswith("SourceShapeError:")


def test_t4_s3_idle_slots_and_eligible_issues_conjunction():
    def cap(lanes, eligible):
        digest = generate_digest(snapshot(lanes=lanes, eligible_issue_count=eligible))
        return rows_of(digest, "S3")[0]

    idle = [{"lane_id": "lane-a", "active_task_id": None}]
    busy = [{"lane_id": "lane-b", "active_task_id": "issue:#9"}]
    both = idle + busy
    assert cap(both, 3)["state"] == "stagnant"
    assert cap(both, 3)["substate"] == "idle-with-eligible-work"
    assert cap(both, 0)["substate"] == "idle"
    assert cap(both, 0)["state"] == "healthy"
    assert cap(busy, 3)["substate"] == "saturated"
    assert cap(busy, 3)["state"] == "healthy"
    row = cap(both, 3)
    assert row["metrics"]["idle_slots"] == 1
    assert row["metrics"]["eligible_issues"] == 3


def test_t5_s4_queue_states_growing_draining_frozen():
    def queue_state(entered_hours_ago, exited_hours_ago):
        item = {
            "item_id": "q1",
            "entered_at": iso(CLOCK - timedelta(hours=entered_hours_ago)),
            "exited_at": (
                None
                if exited_hours_ago is None
                else iso(CLOCK - timedelta(hours=exited_hours_ago))
            ),
        }
        digest = generate_digest(snapshot(queue=[item]))
        return rows_of(digest, "S4")[0]

    growing = queue_state(1.0, None)
    draining = queue_state(200.0, 1.0)
    frozen = queue_state(200.0, 200.0)
    assert growing["substate"] == "growing"
    assert draining["substate"] == "draining"
    assert frozen["substate"] == "frozen"
    assert growing["state"] == "healthy"
    assert draining["state"] == "healthy"
    assert frozen["state"] == "stagnant"
    assert growing["metrics"]["inflow"] == 1
    assert draining["metrics"]["inflow"] == 0
    assert frozen["metrics"]["inflow"] == 0
    assert frozen["metrics"]["outflow"] == 0


def test_t6_digest_never_mutates_inputs():
    rich = snapshot(
        claims=[
            {"subject_id": "issue:#1", "holder": "codex", "last_progress_at": None},
            {
                "subject_id": "issue:#2",
                "holder": "claude",
                "last_progress_at": iso(CLOCK),
            },
        ],
        leases=[
            {
                "lease_id": "L1",
                "session_id": "s1",
                "heartbeat_at": iso(CLOCK),
                "heartbeat_interval_hours": 1.0,
            }
        ],
        lanes=[{"lane_id": "lane-a", "active_task_id": None}],
        eligible_issue_count=2,
        queue=[{"item_id": "q1", "entered_at": iso(CLOCK), "exited_at": None}],
    )
    before = copy.deepcopy(rich)
    generate_digest(rich)
    assert rich == before


def test_t7_unreadable_source_yields_named_error_not_zero():
    digest = generate_digest(snapshot(claims="not-a-list"))
    (err,) = errors_of(digest, "claims")
    assert err["error"].startswith("SourceShapeError:")
    assert rows_of(digest, "S1") == []
    summary = digest["summary"]
    assert summary["healthy"] + summary["stagnant"] == sum(
        1 for row in digest["signals"] if row["state"] in ("healthy", "stagnant")
    )


def test_t7b_affected_signal_rows_land_in_unknown_counts():
    """A missing clock makes every subject unknown — never silently healthy."""
    digest = generate_digest(
        snapshot(
            snapshot_clock=None,
            claims=[
                {
                    "subject_id": "issue:#1",
                    "holder": "codex",
                    "last_progress_at": iso(CLOCK),
                }
            ],
        )
    )
    (row,) = rows_of(digest, "S1")
    assert row["state"] == "unknown"
    assert row["age_hours"] is None
    assert digest["summary"]["unknown"] == sum(
        1 for r in digest["signals"] if r["state"] == "unknown"
    )
    assert errors_of(digest, "snapshot_clock")


def test_t8_digest_is_deterministic_and_wall_clock_independent():
    rich = snapshot(
        claims=[
            {
                "subject_id": f"issue:{i}",
                "holder": "codex",
                "last_progress_at": iso(CLOCK - timedelta(hours=25 + i)),
            }
            for i in range(5)
        ]
        + [
            {
                "subject_id": "issue:#1",
                "holder": "claude",
                "last_progress_at": iso(CLOCK - timedelta(hours=1)),
            }
        ],
        lanes=[{"lane_id": "lane-a", "active_task_id": None}],
        eligible_issue_count=1,
        queue=[{"item_id": "q1", "entered_at": iso(CLOCK), "exited_at": None}],
    )
    first = render_digest(generate_digest(rich))
    second = render_digest(generate_digest(rich))
    assert first == second


def test_t8b_shuffled_record_order_yields_identical_digest():
    claims = [
        {
            "subject_id": "issue:#a",
            "holder": "codex",
            "last_progress_at": iso(CLOCK - timedelta(hours=25)),
        },
        {
            "subject_id": "issue:#b",
            "holder": "claude",
            "last_progress_at": iso(CLOCK - timedelta(hours=2)),
        },
        {"subject_id": "issue:#c", "holder": "jules", "last_progress_at": None},
    ]
    forward = render_digest(generate_digest(snapshot(claims=claims)))
    backward = render_digest(generate_digest(snapshot(claims=list(reversed(claims)))))
    assert forward == backward


def test_t9_unknown_state_for_missing_timestamps():
    digest = generate_digest(
        snapshot(
            claims=[
                {"subject_id": "issue:#1", "holder": "codex", "last_progress_at": None}
            ]
        )
    )
    (row,) = rows_of(digest, "S1")
    assert row["state"] == "unknown"
    assert row["age_hours"] is None
    assert digest["summary"]["healthy"] == 0


def test_t10_huge_snapshot_counts_without_overflow():
    n = 200_000
    claims = [
        {
            "subject_id": f"issue:#{i:06d}",
            "holder": "codex",
            "last_progress_at": iso(CLOCK - timedelta(hours=25 if i % 2 else 1)),
        }
        for i in range(n)
    ]
    digest = generate_digest(
        snapshot(claims=claims, eligible_issue_count=2**40, lanes=[])
    )
    s1 = rows_of(digest, "S1")
    assert len(s1) == n
    states = [row["state"] for row in s1]
    assert states.count("stagnant") == 100_000
    assert states.count("healthy") == 100_000
    assert digest["summary"]["stagnant"] == 100_000
    s3 = rows_of(digest, "S3")[0]
    assert s3["metrics"]["eligible_issues"] == 2**40
    assert isinstance(s3["metrics"]["eligible_issues"], int)
    assert json_loads_roundtrip(digest)


def json_loads_roundtrip(digest):
    import json

    return json.loads(render_digest(digest))["schema_version"] == SCHEMA_VERSION


def test_bool_is_rejected_as_count():
    digest = generate_digest(
        snapshot(
            lanes=[{"lane_id": "lane-a", "active_task_id": None}],
            eligible_issue_count=True,
        )
    )
    (row,) = rows_of(digest, "S3")
    assert row["state"] == "unknown"
    (err,) = errors_of(digest, "eligible_issue_count")
    assert "bool" in err["error"]


def test_nan_or_inf_duration_yields_unknown():
    for bad in (float("nan"), float("inf")):
        digest = generate_digest(
            snapshot(
                leases=[
                    {
                        "lease_id": "L1",
                        "session_id": "s1",
                        "heartbeat_at": iso(CLOCK),
                        "heartbeat_interval_hours": bad,
                    }
                ]
            )
        )
        (row,) = rows_of(digest, "S2")
        assert row["state"] == "unknown"
        assert row["age_hours"] is None or math.isfinite(row["age_hours"])
        assert errors_of(digest, "leases")


def test_future_event_is_unknown_never_negative_age():
    digest = generate_digest(
        snapshot(
            claims=[
                {
                    "subject_id": "issue:#1",
                    "holder": "codex",
                    "last_progress_at": iso(CLOCK + timedelta(hours=1)),
                }
            ]
        )
    )
    (row,) = rows_of(digest, "S1")
    assert row["state"] == "unknown"
    assert errors_of(digest, "claims")


def test_duplicate_subject_ids_are_validation_error_and_unknown():
    claim = {
        "subject_id": "issue:#1",
        "holder": "codex",
        "last_progress_at": iso(CLOCK - timedelta(hours=25)),
    }
    digest = generate_digest(snapshot(claims=[claim, dict(claim)]))
    (row,) = rows_of(digest, "S1")
    assert row["state"] == "unknown"
    assert errors_of(digest, "claims")


def test_cyclic_record_field_yields_typed_error_without_hanging():
    cyclic = {
        "subject_id": "issue:#1",
        "holder": "codex",
        "last_progress_at": iso(CLOCK),
    }
    cyclic["loop"] = {"self": cyclic}
    digest = generate_digest(snapshot(claims=[cyclic]))
    (row,) = rows_of(digest, "S1")
    assert row["state"] == "unknown"
    (err,) = errors_of(digest, "claims")
    assert err["error"].startswith("RecordValidationError:")


def test_s5_omitted_without_pr_activity_source_and_present_with_it():
    quiet = generate_digest(snapshot())
    assert rows_of(quiet, "S5") == []
    digest = generate_digest(
        snapshot(
            prs=[
                {
                    "subject_id": "pr:#7",
                    "last_activity_at": iso(CLOCK - timedelta(hours=73)),
                }
            ]
        )
    )
    (row,) = rows_of(digest, "S5")
    assert row["state"] == "stagnant"
    assert row["threshold_hours"] == 72.0
    assert row["threshold_basis"] == "spec-proposal"


def test_digest_shaped_input_never_fabricates_rows():
    rich = snapshot(
        claims=[
            {
                "subject_id": "issue:#1",
                "holder": "codex",
                "last_progress_at": iso(CLOCK - timedelta(hours=25)),
            }
        ]
    )
    fed_back = generate_digest(generate_digest(rich))
    assert all(row["state"] != "healthy" for row in fed_back["signals"])
    assert errors_of(fed_back, "snapshot_clock")
    assert errors_of(fed_back, "leases")


def test_row_schema_and_generated_at_come_from_snapshot_clock():
    digest = generate_digest(snapshot())
    assert digest["schema_version"] == SCHEMA_VERSION
    assert digest["generated_at"] == iso(CLOCK)
    assert digest["window"]["evaluated_at"] == iso(CLOCK)
    assert digest["window"]["lookback_hours"] == 168
    # The only named error for a bare snapshot is the S2 lease degradation.
    assert [err["source"] for err in digest["source_errors"]] == ["leases"]
    for row in digest["signals"]:
        assert set(row) == ROW_FIELDS


def test_s6_claimed_issue_without_devlog_entry_is_stagnant():
    digest = generate_digest(
        snapshot(
            in_flight_issues=[
                {"subject_id": "issue:#17211", "has_devlog_entry": False},
                {"subject_id": "issue:#17132", "has_devlog_entry": True},
            ]
        )
    )
    by_id = {row["subject_id"]: row for row in rows_of(digest, "S6")}
    assert by_id["issue:#17211"]["state"] == "stagnant"
    assert by_id["issue:#17211"]["substate"] == "claimed-without-devlog-entry"
    assert by_id["issue:#17211"]["metrics"] == {"has_devlog_entry": False}
    assert by_id["issue:#17211"]["threshold_hours"] is None
    assert by_id["issue:#17211"]["age_hours"] is None
    assert by_id["issue:#17132"]["state"] == "healthy"
    assert by_id["issue:#17132"]["metrics"] == {"has_devlog_entry": True}
    assert by_id["issue:#17132"]["threshold_basis"].startswith("audit-rule:")


def test_s6_omitted_without_in_flight_source():
    assert rows_of(generate_digest(snapshot()), "S6") == []


@pytest.mark.parametrize("bad_flag", [1, 0, "yes", None, float("nan"), float("inf")])
def test_s6_non_bool_devlog_flag_is_unknown(bad_flag):
    digest = generate_digest(
        snapshot(
            in_flight_issues=[{"subject_id": "issue:#1", "has_devlog_entry": bad_flag}]
        )
    )
    (row,) = rows_of(digest, "S6")
    assert row["state"] == "unknown"
    assert row["metrics"] == {}
    (err,) = errors_of(digest, "in_flight_issues")
    assert "has_devlog_entry must be a bool" in err["error"]


def test_s6_missing_devlog_flag_is_unknown():
    digest = generate_digest(snapshot(in_flight_issues=[{"subject_id": "issue:#1"}]))
    (row,) = rows_of(digest, "S6")
    assert row["state"] == "unknown"
    assert errors_of(digest, "in_flight_issues")


def test_s6_duplicate_subject_is_unknown():
    record = {"subject_id": "issue:#1", "has_devlog_entry": True}
    digest = generate_digest(snapshot(in_flight_issues=[record, dict(record)]))
    (row,) = rows_of(digest, "S6")
    assert row["state"] == "unknown"
    assert errors_of(digest, "in_flight_issues")


def test_rendered_rows_sorted_by_signal_then_subject():
    digest = generate_digest(
        snapshot(
            claims=[
                {
                    "subject_id": "issue:#z",
                    "holder": "a",
                    "last_progress_at": iso(CLOCK),
                },
                {
                    "subject_id": "issue:#a",
                    "holder": "b",
                    "last_progress_at": iso(CLOCK),
                },
            ]
        )
    )
    rendered = render_digest(digest)
    import json

    subjects = [row["subject_id"] for row in json.loads(rendered)["signals"]]
    assert subjects == sorted(subjects)
