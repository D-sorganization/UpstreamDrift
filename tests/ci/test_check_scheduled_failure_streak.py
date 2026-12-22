"""Failing-first offline unit tests for scheduled workflow failure streak detection."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from scripts.ci.check_scheduled_failure_streak import (
    ScheduledStreakValidationError,
    WorkflowStreakResult,
    detect_scheduled_failure_streaks,
    render_streak_report,
)

pytestmark = pytest.mark.unit

FIXED_NOW = datetime(2026, 10, 20, 12, 0, 0, tzinfo=timezone.utc)


def _run(
    run_id: int,
    created_at: str,
    conclusion: str | None = "failure",
    *,
    event: str = "schedule",
    status: str = "completed",
    html_url: str | None = None,
) -> dict[str, object]:
    return {
        "id": run_id,
        "event": event,
        "status": status,
        "conclusion": conclusion,
        "created_at": created_at,
        "html_url": html_url or f"https://github.com/org/repo/actions/runs/{run_id}",
    }


def test_two_consecutive_failures_cross_threshold() -> None:
    runs = {
        "CI Standard": [
            _run(1002, "2026-10-19T06:37:17Z", "failure"),
            _run(1001, "2026-10-18T06:37:17Z", "failure"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    assert result.workflow_name == "CI Standard"
    assert result.consecutive_failures == 2
    assert result.latest_failing_run_id == 1002
    assert (
        result.latest_failing_run_url == "https://github.com/org/repo/actions/runs/1002"
    )
    assert result.first_failure_timestamp == "2026-10-18T06:37:17Z"
    assert result.threshold_crossed is True


def test_failure_then_success_then_failure_does_not_cross_threshold() -> None:
    runs = {
        "CI Standard": [
            _run(1003, "2026-10-19T06:00:00Z", "failure"),
            _run(1002, "2026-10-18T06:00:00Z", "success"),
            _run(1001, "2026-10-17T06:00:00Z", "failure"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    assert result.consecutive_failures == 1
    assert result.threshold_crossed is False


def test_cancelled_run_is_not_a_failure_and_stops_streak_per_rule_1() -> None:
    runs = {
        "CI Standard": [
            _run(2003, "2026-10-19T06:00:00Z", "failure"),
            _run(2002, "2026-10-18T06:00:00Z", "cancelled"),
            _run(2001, "2026-10-17T06:00:00Z", "failure"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    assert result.consecutive_failures == 1
    assert result.threshold_crossed is False


def test_skipped_opt_in_run_is_not_a_failure_and_stops_streak_per_rule_1() -> None:
    runs = {
        "Heavy Integration Tests (Opt-In)": [
            _run(3002, "2026-10-19T02:20:07Z", "skipped"),
            _run(3001, "2026-10-18T02:20:07Z", "skipped"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    assert result.consecutive_failures == 0
    assert result.threshold_crossed is False


def test_out_of_order_runs_produce_same_result_as_sorted_input() -> None:
    ordered = [
        _run(4003, "2026-10-19T06:00:00Z", "failure"),
        _run(4002, "2026-10-19T06:00:00Z", "failure"),
        _run(4001, "2026-10-17T06:00:00Z", "success"),
    ]
    shuffled = [ordered[2], ordered[0], ordered[1]]
    res_ordered = detect_scheduled_failure_streaks({"CI": ordered}, now=FIXED_NOW)
    res_shuffled = detect_scheduled_failure_streaks({"CI": shuffled}, now=FIXED_NOW)
    assert res_shuffled == res_ordered
    assert res_shuffled[0].latest_failing_run_id == 4003


def test_duplicate_run_ids_are_counted_once() -> None:
    dup = _run(5001, "2026-10-19T06:00:00Z", "failure")
    (result,) = detect_scheduled_failure_streaks(
        {"CI": [dup, dict(dup)]}, now=FIXED_NOW
    )
    assert result.consecutive_failures == 1
    assert result.threshold_crossed is False


def test_empty_run_list_yields_no_alert() -> None:
    (result,) = detect_scheduled_failure_streaks({"CI": []}, now=FIXED_NOW)
    assert result.consecutive_failures == 0
    assert result.latest_failing_run_id is None
    assert result.latest_failing_run_url is None
    assert result.first_failure_timestamp is None
    assert result.threshold_crossed is False


def test_disabled_workflow_yields_no_alert() -> None:
    runs = {
        "CI Standard": [
            _run(6002, "2026-10-19T06:00:00Z", "failure"),
            _run(6001, "2026-10-18T06:00:00Z", "failure"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(
        runs,
        now=FIXED_NOW,
        workflow_states={"CI Standard": "disabled_manually"},
    )
    assert result.consecutive_failures == 0
    assert result.threshold_crossed is False


def test_null_conclusion_is_treated_as_not_a_failure() -> None:
    runs = {
        "CI Standard": [
            _run(7003, "2026-10-19T08:00:00Z", None, status="in_progress"),
            _run(7002, "2026-10-19T06:00:00Z", "failure"),
            _run(7001, "2026-10-18T06:00:00Z", "failure"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    assert result.consecutive_failures == 0
    assert result.threshold_crossed is False


def test_streak_longer_than_threshold_reports_true_count() -> None:
    runs = {
        "CI Standard": [
            _run(8004, "2026-10-19T04:00:00Z", "failure"),
            _run(8003, "2026-10-19T03:00:00Z", "timed_out"),
            _run(8002, "2026-10-19T02:00:00Z", "startup_failure"),
            _run(8001, "2026-10-19T01:00:00Z", "failure"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    assert result.consecutive_failures == 4
    assert result.threshold_crossed is True


def test_report_body_names_threshold_and_both_run_urls() -> None:
    runs = {
        "CI Standard": [
            _run(9002, "2026-10-19T06:37:17Z", "failure"),
            _run(9001, "2026-10-18T06:37:17Z", "failure"),
        ]
    }
    results = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    body = render_streak_report(results, threshold=2)
    assert "Alert threshold: 2 consecutive failed scheduled runs." in body
    assert "https://github.com/org/repo/actions/runs/9002" in body
    assert "https://github.com/org/repo/actions/runs/9001" in body


def test_emitted_report_is_stable_across_two_invocations() -> None:
    runs = {
        "CI Standard": [
            _run(9102, "2026-10-19T06:37:17Z", "failure"),
            _run(9101, "2026-10-18T06:37:17Z", "failure"),
        ]
    }
    body_a = render_streak_report(
        detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2),
        threshold=2,
    )
    body_b = render_streak_report(
        detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2),
        threshold=2,
    )
    assert body_a == body_b


def test_non_schedule_events_are_ignored() -> None:
    runs = {
        "CI": [
            _run(11002, "2026-10-19T07:00:00Z", "failure", event="push"),
            _run(11001, "2026-10-19T06:00:00Z", "failure"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    assert result.consecutive_failures == 1


def test_non_utc_offset_is_normalized_to_utc() -> None:
    runs = {
        "CI Standard": [
            _run(9202, "2026-10-19T08:37:17+02:00", "failure"),
            _run(9201, "2026-10-18T01:37:17-05:00", "failure"),
        ]
    }
    (result,) = detect_scheduled_failure_streaks(runs, now=FIXED_NOW, threshold=2)
    assert result.first_failure_timestamp == "2026-10-18T06:37:17Z"
    assert result.threshold_crossed is True


def test_forged_record_threshold_crossed_is_recomputed() -> None:
    forged_alert = WorkflowStreakResult(
        workflow_name="CI",
        consecutive_failures=1,
        latest_failing_run_id=1,
        latest_failing_run_url="https://github.com/org/repo/actions/runs/1",
        first_failure_timestamp="2026-10-19T00:00:00Z",
        threshold_crossed=True,
        failing_run_urls=("https://github.com/org/repo/actions/runs/1",),
    )
    forged_all_clear = WorkflowStreakResult(
        workflow_name="CI2",
        consecutive_failures=3,
        latest_failing_run_id=2,
        latest_failing_run_url="https://github.com/org/repo/actions/runs/2",
        first_failure_timestamp="2026-10-18T00:00:00Z",
        threshold_crossed=False,
        failing_run_urls=("https://github.com/org/repo/actions/runs/2",),
    )
    body = render_streak_report((forged_alert, forged_all_clear), threshold=2)
    assert "https://github.com/org/repo/actions/runs/1" not in body
    assert "https://github.com/org/repo/actions/runs/2" in body


@pytest.mark.parametrize(
    ("payload", "kwargs", "expected_code"),
    [
        ({"CI": []}, {"threshold": True}, "INVALID_THRESHOLD_TYPE"),
        ({"CI": [_run(True, "2026-10-19T00:00:00Z")]}, {}, "INVALID_RUN_ID_TYPE"),
        ({"CI": []}, {"threshold": float("nan")}, "NON_FINITE_NUMBER"),
        ({"CI": []}, {"threshold": float("inf")}, "NON_FINITE_NUMBER"),
        ({"CI": []}, {"threshold": float("-inf")}, "NON_FINITE_NUMBER"),
        ({"CI": [_run(10**400, "2026-10-19T00:00:00Z")]}, {}, "RUN_ID_OUT_OF_RANGE"),
        ({"CI": {"id": 1}}, {}, "INVALID_RUN_LIST_TYPE"),
        (
            {
                "CI": [
                    {
                        "id": 1,
                        "event": "schedule",
                        "status": "completed",
                        "created_at": "2026-10-19T00:00:00Z",
                        "html_url": "https://github.com/org/repo/actions/runs/1",
                    }
                ]
            },
            {},
            "MISSING_RUN_FIELD",
        ),
        ({"CI": [_run(1, "10/19/2026 06:37:17")]}, {}, "INVALID_TIMESTAMP"),
        ({"CI": [_run(1, "2026-10-21T00:00:00Z")]}, {}, "FUTURE_TIMESTAMP"),
        ({"CI": [_run(1, "2026-10-19T00:00:00Z", "bogus")]}, {}, "UNKNOWN_CONCLUSION"),
        (
            {
                "CI": [
                    _run(1, "2026-10-19T00:00:00Z", "failure"),
                    _run(1, "2026-10-19T00:00:00Z", "success"),
                ]
            },
            {},
            "CONFLICTING_DUPLICATE_RUN_ID",
        ),
    ],
)
def test_input_validation_rejects_invalid_inputs(
    payload: dict[str, object], kwargs: dict[str, object], expected_code: str
) -> None:
    with pytest.raises(ScheduledStreakValidationError) as exc_info:
        detect_scheduled_failure_streaks(payload, now=FIXED_NOW, **kwargs)  # type: ignore[arg-type]
    assert exc_info.value.code == expected_code


def test_cyclic_input_raises_typed_error_instead_of_recursion_error() -> None:
    cyclic: dict[str, object] = {}
    cyclic["CI"] = cyclic
    with pytest.raises(ScheduledStreakValidationError) as exc_info:
        detect_scheduled_failure_streaks(cyclic, now=FIXED_NOW)
    assert exc_info.value.code == "CYCLIC_OR_DEEP_INPUT"
