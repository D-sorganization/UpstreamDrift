"""Contract tests for the scheduled-failure streak watcher (issue #16701).

The weekly Heavy Integration Tests lane died on 2026-10-18 and stayed dead for
nine scheduled runs because nothing looked at it (#16701). The watcher turns
"any scheduled workflow failed on consecutive runs" into an alert, so a lane
that silently rots is visible within one day instead of one quarter.

These tests exercise the production entry point
``scripts/ci/check_scheduled_failure_streak.py`` — the same module the
``Scheduled Failure Watch`` workflow executes — not a copy of its logic.
"""

from __future__ import annotations

import json
import sys
from importlib import util
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "ci" / "check_scheduled_failure_streak.py"
_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "scheduled-failure-watch.yml"


def _load_module() -> Any:
    """Load the watcher script by path without shadowing real packages."""
    spec = util.spec_from_file_location(
        "scheduled_failure_streak_under_test", _SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load scheduled failure streak script")
    module = util.module_from_spec(spec)
    # Register before exec_module so @dataclass field annotation resolution
    # finds the module in sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run(
    name: str,
    conclusion: str,
    *,
    run_id: int,
    event: str = "schedule",
    status: str = "completed",
) -> dict[str, Any]:
    """Build one Actions run record shaped like the REST payload."""
    return {
        "id": run_id,
        "name": name,
        "event": event,
        "status": status,
        "conclusion": conclusion,
        "created_at": f"2026-12-{run_id:02d}T02:00:00Z",
        "html_url": f"https://github.com/o/r/actions/runs/{run_id}",
    }


def _payload(*runs: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the runs newest-first, as the Actions API orders them."""
    return sorted(runs, key=lambda run: run["id"], reverse=True)


def test_single_scheduled_failure_is_below_the_alert_threshold() -> None:
    mod = _load_module()
    runs = _payload(_run("Weekly Lane", "failure", run_id=5))
    assert mod.scheduled_failure_streaks(runs, min_streak=2) == []


def test_two_consecutive_scheduled_failures_alert_with_the_full_streak() -> None:
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=5),
        _run("Weekly Lane", "failure", run_id=4),
        _run("Weekly Lane", "success", run_id=3),
    )
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.workflow for streak in streaks] == ["Weekly Lane"]
    assert streaks[0].consecutive_failures == 2
    assert streaks[0].latest_run_id == 5
    assert streaks[0].latest_html_url.endswith("/runs/5")


def test_a_passing_run_resets_the_streak() -> None:
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=7),
        _run("Weekly Lane", "success", run_id=6),
        _run("Weekly Lane", "failure", run_id=5),
        _run("Weekly Lane", "failure", run_id=4),
    )
    assert mod.scheduled_failure_streaks(runs, min_streak=2) == []


def test_timeouts_count_as_failures() -> None:
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "timed_out", run_id=2),
        _run("Weekly Lane", "failure", run_id=1),
    )
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.consecutive_failures for streak in streaks] == [2]


def test_non_verdict_conclusions_neither_extend_nor_reset_a_streak() -> None:
    """Cancellation and skipping say nothing about the lane's health."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=4),
        _run("Weekly Lane", "cancelled", run_id=3),
        _run("Weekly Lane", "skipped", run_id=2),
        _run("Weekly Lane", "failure", run_id=1),
    )
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.consecutive_failures for streak in streaks] == [2]


def test_the_link_is_the_newest_failure_not_a_newer_non_verdict_run() -> None:
    """Pointing a "latest failing run" at a cancelled run is misleading."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "cancelled", run_id=9),
        _run("Weekly Lane", "failure", run_id=8),
        _run("Weekly Lane", "failure", run_id=7),
    )
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.consecutive_failures for streak in streaks] == [2]
    assert streaks[0].latest_run_id == 8
    assert streaks[0].latest_html_url.endswith("/runs/8")


def test_only_scheduled_verdicts_are_considered() -> None:
    """Push failures and unfinished runs are not evidence of a dead cron."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=7),
        _run("Weekly Lane", "failure", run_id=6, event="push"),
        _run("Weekly Lane", "", run_id=5, status="in_progress"),
        _run("Weekly Lane", "failure", run_id=4),
        _run("Weekly Lane", "success", run_id=3),
    )
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.consecutive_failures for streak in streaks] == [2]
    assert [streak.latest_run_id for streak in streaks] == [7]


def test_streaks_are_ordered_by_length_then_workflow_name() -> None:
    mod = _load_module()
    runs = _payload(
        _run("Short Streak", "failure", run_id=9),
        _run("Short Streak", "failure", run_id=8),
        _run("Long Streak", "failure", run_id=7),
        _run("Long Streak", "failure", run_id=6),
        _run("Long Streak", "failure", run_id=5),
    )
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.workflow for streak in streaks] == ["Long Streak", "Short Streak"]


def test_threshold_is_configurable() -> None:
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=3),
        _run("Weekly Lane", "failure", run_id=2),
        _run("Weekly Lane", "failure", run_id=1),
    )
    assert len(mod.scheduled_failure_streaks(runs, min_streak=2)) == 1
    assert len(mod.scheduled_failure_streaks(runs, min_streak=4)) == 0


def test_unsorted_payload_is_still_evaluated_newest_first() -> None:
    mod = _load_module()
    runs = [
        _run("Weekly Lane", "success", run_id=1),
        _run("Weekly Lane", "failure", run_id=3),
        _run("Weekly Lane", "failure", run_id=2),
    ]
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.consecutive_failures for streak in streaks] == [2]


@pytest.mark.parametrize(
    "record",
    [
        {"name": "Lane"},
        {"id": 1},
        {"id": 1, "name": "Lane", "event": "schedule", "status": "completed"},
    ],
)
def test_incomplete_run_records_fail_closed(record: dict[str, Any]) -> None:
    """A record the watcher cannot classify must abort, not be guessed at."""
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.scheduled_failure_streaks([record], min_streak=2)


def test_non_mapping_record_is_rejected() -> None:
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.scheduled_failure_streaks(["not-a-run"], min_streak=2)


def test_threshold_below_one_is_rejected() -> None:
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.scheduled_failure_streaks([], min_streak=0)


def test_load_runs_accepts_both_payload_shapes(tmp_path: Path) -> None:
    mod = _load_module()
    runs = [_run("Weekly Lane", "failure", run_id=1)]
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"workflow_runs": runs}), encoding="utf-8")
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps(runs), encoding="utf-8")
    assert mod.load_runs(wrapped.read_text(encoding="utf-8")) == runs
    assert mod.load_runs(bare.read_text(encoding="utf-8")) == runs


def test_load_runs_rejects_a_payload_without_runs() -> None:
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.load_runs('{"unexpected": true}')
    with pytest.raises(ValueError):
        mod.load_runs("not json at all")
    with pytest.raises(ValueError):
        mod.load_runs("[]")


def test_load_runs_accepts_the_paginated_json_lines_stream() -> None:
    """``gh api --paginate`` concatenates payloads; the sweep must parse them."""
    mod = _load_module()
    runs = [
        _run("Weekly Lane", "failure", run_id=2),
        _run("Weekly Lane", "failure", run_id=1),
    ]
    stream = "\n".join(json.dumps({"workflow_runs": [run]}) for run in runs)
    streaks = mod.scheduled_failure_streaks(mod.load_runs(stream), min_streak=2)
    assert [streak.consecutive_failures for streak in streaks] == [2]


def test_report_names_each_offending_workflow_and_links_the_run() -> None:
    mod = _load_module()
    runs = _payload(
        _run("Heavy Integration Tests (Opt-In)", "failure", run_id=5),
        _run("Heavy Integration Tests (Opt-In)", "failure", run_id=4),
        _run("Nightly Lane", "failure", run_id=3),
        _run("Nightly Lane", "failure", run_id=2),
    )
    report = mod.render_report(
        mod.scheduled_failure_streaks(runs, min_streak=2), min_streak=2
    )
    assert "Heavy Integration Tests (Opt-In)" in report
    assert "Nightly Lane" in report
    assert "/runs/5" in report
    assert "| 2 |" in report


def test_report_states_all_clear_when_no_workflow_is_alerting() -> None:
    mod = _load_module()
    report = mod.render_report([], min_streak=2)
    assert "no scheduled workflow" in report.lower()


def test_main_writes_report_and_status_without_failing_the_lane(tmp_path: Path) -> None:
    """The watcher reports; a red watcher run would be alert noise, not signal."""
    mod = _load_module()
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(
        json.dumps(
            {
                "workflow_runs": _payload(
                    _run("Weekly Lane", "failure", run_id=5),
                    _run("Weekly Lane", "failure", run_id=4),
                )
            }
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.md"
    status_path = tmp_path / "status.json"
    code = mod.main(
        [
            "--runs-file",
            str(runs_path),
            "--min-streak",
            "2",
            "--report",
            str(report_path),
            "--status",
            str(status_path),
        ]
    )
    assert code == 0
    assert "Weekly Lane" in report_path.read_text(encoding="utf-8")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["alert"] is True
    assert status["min_streak"] == 2
    assert status["workflows"] == [
        {"workflow": "Weekly Lane", "consecutive_failures": 2, "latest_run_id": 5}
    ]


def test_main_reports_no_alert_on_a_clean_history(tmp_path: Path) -> None:
    mod = _load_module()
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(
        json.dumps([_run("Weekly Lane", "success", run_id=5)]), encoding="utf-8"
    )
    report_path = tmp_path / "report.md"
    status_path = tmp_path / "status.json"
    code = mod.main(
        [
            "--runs-file",
            str(runs_path),
            "--report",
            str(report_path),
            "--status",
            str(status_path),
        ]
    )
    assert code == 0
    assert json.loads(status_path.read_text(encoding="utf-8"))["alert"] is False


def test_main_fails_on_unreadable_input(tmp_path: Path) -> None:
    mod = _load_module()
    missing = tmp_path / "missing.json"
    assert mod.main(["--runs-file", str(missing)]) == 2


def test_workflow_wires_the_script_and_files_an_issue() -> None:
    """The alert must be reachable, not an unwired seam."""
    text = _WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "check_scheduled_failure_streak.py" in text
    assert "actions/github-script" in text
    assert "issues: write" in text
    assert "cron:" in text


def test_scheduled_workflow_names_come_from_the_checkout() -> None:
    """The sweep must know which lanes are scheduled before querying the API.

    A global run listing cannot prove a weekly lane is healthy — its earlier
    failures age out of the window — so the per-lane sweep is driven by the
    workflow definitions themselves.
    """
    mod = _load_module()
    names = mod.scheduled_workflow_names(_REPO_ROOT / ".github" / "workflows")
    assert "heavy-tests-opt-in.yml" in names
    assert "scheduled-failure-watch.yml" in names
    assert "lint-workflow-files.yml" not in names


def test_scheduled_workflow_names_reject_a_missing_directory(tmp_path: Path) -> None:
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.scheduled_workflow_names(tmp_path / "absent")


def test_list_scheduled_workflows_flag_lists_file_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_module()
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    (workflows / "cron-lane.yml").write_text(
        'on:\n  schedule:\n    - cron: "0 2 * * 0"\njobs: {}\n', encoding="utf-8"
    )
    (workflows / "pr-only.yml").write_text(
        "on:\n  pull_request:\njobs: {}\n", encoding="utf-8"
    )
    code = mod.main(["--list-scheduled-workflows", "--workflows-dir", str(workflows)])
    assert code == 0
    assert capsys.readouterr().out.split() == ["cron-lane.yml"]
