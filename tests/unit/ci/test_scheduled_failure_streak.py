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
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from importlib import util
from pathlib import Path
from typing import Any

import pytest
import yaml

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


def test_one_failure_in_each_of_two_workflows_does_not_alert() -> None:
    """Streaks are per workflow; pooled single failures are not a streak."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=5),
        _run("Other Lane", "failure", run_id=4),
    )
    assert mod.scheduled_failure_streaks(runs, min_streak=2) == []


def test_action_required_is_neutral_between_failures() -> None:
    """``action_required`` neither extends nor resets a streak."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=5),
        _run("Weekly Lane", "action_required", run_id=4),
        _run("Weekly Lane", "failure", run_id=3),
    )
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.consecutive_failures for streak in streaks] == [2]


def test_no_duplicate_streak_seam_module() -> None:
    """The watcher above is the single streak implementation (#16701)."""
    seam_path = _REPO_ROOT / "scripts" / "ci" / "pinned_tools_root_streak_seam_16701.py"
    assert not seam_path.exists()


def test_forged_record_recomputes_the_verdict() -> None:
    """Mutating a conclusion must change the verdict; nothing is cached."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=5),
        _run("Weekly Lane", "failure", run_id=4),
    )
    assert len(mod.scheduled_failure_streaks(runs, min_streak=2)) == 1
    runs[0]["conclusion"] = "success"
    assert mod.scheduled_failure_streaks(runs, min_streak=2) == []


@pytest.mark.parametrize(
    "bad_threshold", [True, False, 2.0, float("nan"), float("inf"), "2", None]
)
def test_bool_and_non_int_thresholds_are_rejected(bad_threshold: Any) -> None:
    """DbC: ``bool``/non-``int`` thresholds fail before any comparison."""
    mod = _load_module()
    runs = _payload(_run("Weekly Lane", "failure", run_id=5))
    with pytest.raises((TypeError, ValueError)):
        mod.scheduled_failure_streaks(runs, min_streak=bad_threshold)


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


def test_startup_failures_count_as_failures() -> None:
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "startup_failure", run_id=2),
        _run("Weekly Lane", "failure", run_id=1),
    )
    streaks = mod.scheduled_failure_streaks(runs, min_streak=2)
    assert [streak.consecutive_failures for streak in streaks] == [2]


def test_a_repeated_run_is_counted_once() -> None:
    mod = _load_module()
    run = _run("Weekly Lane", "failure", run_id=1)
    assert mod.scheduled_failure_streaks([run, dict(run)], min_streak=2) == []


def test_conflicting_records_for_one_run_id_fail_closed() -> None:
    mod = _load_module()
    runs = [
        _run("Weekly Lane", "failure", run_id=1),
        _run("Weekly Lane", "success", run_id=1),
    ]
    with pytest.raises(ValueError, match="Conflicting records"):
        mod.scheduled_failure_streaks(runs, min_streak=2)


def test_non_verdict_conclusions_neither_extend_nor_reset_a_streak() -> None:
    """Cancellation and skipping say nothing about the lane's health."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=4),
        _run("Weekly Lane", "cancelled", run_id=3),
        _run("Weekly Lane", "skipped", run_id=2),
        _run("Weekly Lane", "stale", run_id=5),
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
        {
            "workflow": "Weekly Lane",
            "consecutive_failures": 2,
            "latest_run_id": 5,
            "first_error": None,
        }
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


# --- sweep completeness ----------------------------------------------------
# A lane whose API sweep failed is missing evidence, not healthy evidence. The
# watcher must never read that gap as an all clear and close the tracker.


def test_sweep_error_record_lists_lanes_sorted_and_deduplicated() -> None:
    mod = _load_module()
    assert mod.sweep_error_lanes("b.yml\na.yaml\n\nb.yml\n") == ("a.yaml", "b.yml")


def test_sweep_error_record_accepts_an_empty_sweep_of_errors() -> None:
    mod = _load_module()
    assert mod.sweep_error_lanes("") == ()


@pytest.mark.parametrize("record", ["not-a-workflow", "nested/dir.yml", "lane.txt"])
def test_a_malformed_sweep_record_fails_loud(record: str) -> None:
    """A completeness record that cannot be trusted is not proof of a sweep."""
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.sweep_error_lanes(record)


def _write_sweep_inputs(
    tmp_path: Path, runs: list[dict[str, Any]], errors: str
) -> tuple[Path, Path, Path, Path]:
    """Materialise the sweep artefacts the workflow hands to ``main``."""
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps(runs), encoding="utf-8")
    errors_path = tmp_path / "sweep_errors.txt"
    errors_path.write_text(errors, encoding="utf-8")
    report_path = tmp_path / "report.md"
    status_path = tmp_path / "status.json"
    return runs_path, errors_path, report_path, status_path


def test_main_denies_the_all_clear_when_a_lane_was_not_swept(tmp_path: Path) -> None:
    """The reviewed defect: a swallowed sweep error used to close the tracker."""
    mod = _load_module()
    runs_path, errors_path, report_path, status_path = _write_sweep_inputs(
        tmp_path,
        [_run("Healthy Lane", "success", run_id=5)],
        "heavy-tests-opt-in.yml\n",
    )
    code = mod.main(
        [
            "--runs-file",
            str(runs_path),
            "--sweep-errors",
            str(errors_path),
            "--min-streak",
            "2",
            "--report",
            str(report_path),
            "--status",
            str(status_path),
        ]
    )
    assert code == 0
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["alert"] is False
    assert status["missing_lanes"] == ["heavy-tests-opt-in.yml"]
    assert status["sweep_incomplete"] is True
    assert status["close_allowed"] is False
    report = report_path.read_text(encoding="utf-8")
    assert "heavy-tests-opt-in.yml" in report
    assert "no scheduled workflow has failed on consecutive runs" not in report.lower()


def test_main_denies_the_all_clear_with_a_streak_and_an_unswept_lane(
    tmp_path: Path,
) -> None:
    """The alert must carry both facts: what is dying and what is unknown."""
    mod = _load_module()
    runs_path, errors_path, report_path, status_path = _write_sweep_inputs(
        tmp_path,
        _payload(
            _run("Weekly Lane", "failure", run_id=5),
            _run("Weekly Lane", "failure", run_id=4),
        ),
        "nightly-cross-engine.yml\n",
    )
    code = mod.main(
        [
            "--runs-file",
            str(runs_path),
            "--sweep-errors",
            str(errors_path),
            "--report",
            str(report_path),
            "--status",
            str(status_path),
        ]
    )
    assert code == 0
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["alert"] is True
    assert status["sweep_incomplete"] is True
    assert status["close_allowed"] is False
    report = report_path.read_text(encoding="utf-8")
    assert "Weekly Lane" in report
    assert "nightly-cross-engine.yml" in report


def test_main_allows_closing_only_after_a_complete_sweep_with_no_streak(
    tmp_path: Path,
) -> None:
    mod = _load_module()
    runs_path, errors_path, report_path, status_path = _write_sweep_inputs(
        tmp_path, [_run("Healthy Lane", "success", run_id=5)], ""
    )
    code = mod.main(
        [
            "--runs-file",
            str(runs_path),
            "--sweep-errors",
            str(errors_path),
            "--report",
            str(report_path),
            "--status",
            str(status_path),
        ]
    )
    assert code == 0
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["alert"] is False
    assert status["sweep_incomplete"] is False
    assert status["close_allowed"] is True
    assert "no scheduled workflow has failed on consecutive runs" in (
        report_path.read_text(encoding="utf-8").lower()
    )


def test_main_without_a_completeness_record_does_not_permit_closing(
    tmp_path: Path,
) -> None:
    """Forgetting the record is an unproven sweep, so the tracker stays open."""
    mod = _load_module()
    runs_path, _errors_path, report_path, status_path = _write_sweep_inputs(
        tmp_path, [_run("Healthy Lane", "success", run_id=5)], ""
    )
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
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["alert"] is False
    assert status["close_allowed"] is False


def test_main_fails_on_an_unreadable_completeness_record(tmp_path: Path) -> None:
    mod = _load_module()
    runs_path, _errors_path, report_path, status_path = _write_sweep_inputs(
        tmp_path, [_run("Healthy Lane", "success", run_id=5)], ""
    )
    code = mod.main(
        [
            "--runs-file",
            str(runs_path),
            "--sweep-errors",
            str(tmp_path / "absent.txt"),
            "--report",
            str(report_path),
            "--status",
            str(status_path),
        ]
    )
    assert code == 2
    assert not status_path.exists()


def test_workflow_denies_the_close_path_on_an_incomplete_sweep() -> None:
    """The shell half of the contract: gaps are recorded and gate the close."""
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = {
        step["name"]: step
        for step in workflow["jobs"]["watch-scheduled-failures"]["steps"]
    }
    sweep = steps["Sweep completed scheduled runs"]["run"]
    assert ": > sweep_errors.txt" in sweep
    assert 'echo "${workflow_file}" >> sweep_errors.txt' in sweep
    assert "no scheduled runs swept" not in sweep
    evaluate = steps["Evaluate failure streaks"]["run"]
    assert "--sweep-errors sweep_errors.txt" in evaluate
    assert 'echo "close_allowed=' in evaluate
    issue_step = steps["Open, update or close the tracking issue"]
    issue_env = issue_step["env"]
    assert issue_env["CLOSE_ALLOWED"] == "${{ steps.evaluate.outputs.close_allowed }}"
    assert issue_env["ALERT"] == "${{ steps.evaluate.outputs.alert }}"
    issue_script = issue_step["with"]["script"]
    assert "CLOSE_ALLOWED" in issue_script
    assert issue_script.index("CLOSE_ALLOWED") < issue_script.index("state: 'closed'")


# --- fail-closed classification (issue #16701 remainder) ----------------------
# An unknown conclusion used to *break* a streak silently, so a lane whose
# newest run the watcher could not classify read as an all clear. The module
# contract says such a record raises instead of being guessed at.


@pytest.mark.parametrize("conclusion", ["bogus", "Success", "FAILURE"])
def test_unknown_conclusion_fails_closed(conclusion: str) -> None:
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", conclusion, run_id=5),
        _run("Weekly Lane", "failure", run_id=4),
        _run("Weekly Lane", "failure", run_id=3),
    )
    with pytest.raises(ValueError, match="unrecognised conclusion"):
        mod.scheduled_failure_streaks(runs, min_streak=2)


@pytest.mark.parametrize("run_id", [0, -1, -999])
def test_non_positive_run_id_is_rejected(run_id: int) -> None:
    mod = _load_module()
    with pytest.raises(ValueError, match="positive"):
        mod.scheduled_failure_streaks(
            [_run("Weekly Lane", "failure", run_id=run_id)], min_streak=2
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(name="   "),
        lambda r: r.update(created_at=""),
        lambda r: r.update(created_at="   "),
        lambda r: r.update(html_url=""),
        lambda r: r.update(html_url="  "),
    ],
)
def test_blank_run_metadata_is_rejected(mutate: Any) -> None:
    mod = _load_module()
    record = _run("Weekly Lane", "failure", run_id=1)
    mutate(record)
    with pytest.raises(ValueError):
        mod.scheduled_failure_streaks([record], min_streak=2)


@pytest.mark.parametrize(
    "bad_threshold", [True, False, 2.0, float("nan"), float("inf"), "2", None, 0, -3]
)
def test_render_report_rejects_bad_thresholds(bad_threshold: Any) -> None:
    mod = _load_module()
    with pytest.raises((TypeError, ValueError)):
        mod.render_report([], min_streak=bad_threshold)


def test_forged_streak_record_is_rejected_by_the_report() -> None:
    """A hand-built streak must not render as a recomputed verdict."""
    mod = _load_module()
    forged = mod.FailureStreak(
        workflow="Weekly Lane",
        consecutive_failures=True,  # type: ignore[arg-type]
        latest_run_id=5,
        latest_html_url="https://github.com/o/r/actions/runs/5",
        earliest_created_at="2026-12-05T02:00:00Z",
    )
    with pytest.raises((TypeError, ValueError)):
        mod.render_report([forged], min_streak=2)


# --- forged sweep verdicts and lane-detection shapes (issue #16701) ---------
# ``_status_document`` recomputes streak verdicts but trusted the sweep
# record verbatim: ``completeness_recorded=1`` read as a complete sweep and
# authorised closing the tracker, and a bare string lane list was shredded
# into single characters. The verdict must fail closed like the streaks.
# The lane scanner likewise missed valid YAML shapes (flow mappings, quoted
# keys), so a lane written in one of those shapes would drop out of the
# watch silently — the exact invisibility that let #16701 fester.


@pytest.mark.parametrize(
    "kwargs",
    [
        {"completeness_recorded": 1},
        {"completeness_recorded": 0},
        {"completeness_recorded": "yes"},
        {"completeness_recorded": None},
        {"missing_lanes": "heavy.yml"},
        {"missing_lanes": ["heavy.yml"]},
        {"missing_lanes": (" ",)},
        {"missing_lanes": (True,)},
        {"missing_lanes": (123,)},
        {"missing_lanes": ("lane.txt",)},
        {"missing_lanes": ("nested/dir.yml",)},
        {"missing_lanes": ("a.yml", "a.yml")},
    ],
)
def test_forged_sweep_verdict_is_rejected(kwargs: dict[str, Any]) -> None:
    mod = _load_module()
    with pytest.raises((TypeError, ValueError)):
        mod.SweepVerdict(**kwargs)


def test_forged_sweep_verdict_is_rejected_by_the_status_document() -> None:
    """Even a verdict assembled bypassing the constructor must not close."""
    mod = _load_module()
    forged = object.__new__(mod.SweepVerdict)
    object.__setattr__(forged, "missing_lanes", ())
    object.__setattr__(forged, "completeness_recorded", 1)
    with pytest.raises((TypeError, ValueError)):
        mod._status_document([], min_streak=2, sweep=forged)


@pytest.mark.parametrize(
    "text",
    [
        'on:\n  schedule: [{cron: "0 0 * * *"}]\njobs: {}\n',
        'on: {schedule: [{cron: "0 0 * * *"}]}\njobs: {}\n',
        'on:\n  "schedule":\n    - cron: "0 0 * * *"\njobs: {}\n',
        "on:\n  'schedule':\n    - \"cron\": '0 0 * * *'\njobs: {}\n",
        'on:\n  schedule:\n  - cron: "0 0 * * *"\njobs: {}\n',
        'on:\n  schedule:\n    - {cron: "0 0 * * *"}\njobs: {}\n',
        'on:\n  schedule: [\n    {cron: "0 0 * * *"}\n  ]\njobs: {}\n',
        'on:\n  schedule:\n    -\n      cron: "0 0 * * *"\njobs: {}\n',
    ],
)
def test_scheduled_workflow_names_detect_valid_yaml_shapes(
    tmp_path: Path, text: str
) -> None:
    mod = _load_module()
    (tmp_path / "lane.yml").write_text(text, encoding="utf-8")
    assert mod.scheduled_workflow_names(tmp_path) == ["lane.yml"]


@pytest.mark.parametrize(
    "text",
    [
        "on:\n  schedule:\njobs: {}\n",
        'on:\n  workflow_dispatch:\n    - cron: "0 0 * * *"\njobs: {}\n',
        '# schedule:\n#   - cron: "0 0 * * *"\non:\n  push:\njobs: {}\n',
        'on:\n  reschedule:\n    - cron: "0 0 * * *"\njobs: {}\n',
    ],
)
def test_scheduled_workflow_names_need_a_real_schedule_and_cron(
    tmp_path: Path, text: str
) -> None:
    mod = _load_module()
    (tmp_path / "lane.yml").write_text(text, encoding="utf-8")
    assert mod.scheduled_workflow_names(tmp_path) == []


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("event", None),
        ("event", 7),
        ("event", []),
        ("event", ""),
        ("event", "Schedule"),
        ("event", "schedule "),
        ("status", None),
        ("status", 1),
        ("status", ""),
        ("status", "Completed"),
        ("status", "completed "),
    ],
)
def test_wrong_type_or_non_canonical_event_or_status_fails_closed(
    tmp_path: Path, field: str, bad_value: Any
) -> None:
    """Wrong-type or non-canonical event/status must exit 2, never all-clear."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=1),
        _run("Weekly Lane", "failure", run_id=2),
    )
    for row in runs:
        row[field] = bad_value
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps({"workflow_runs": runs}), encoding="utf-8")
    sweep_path = tmp_path / "sweep.json"
    sweep_path.write_text("", encoding="utf-8")
    status_path = tmp_path / "status.json"
    rc = mod.main(
        [
            "--runs-file",
            str(runs_path),
            "--sweep-errors",
            str(sweep_path),
            "--status",
            str(status_path),
        ]
    )
    assert rc == 2
    assert not status_path.exists()


def test_valid_two_failed_scheduled_runs_alert_and_block_close(tmp_path: Path) -> None:
    """Control case: two valid failed scheduled runs exit 0 with alert=True."""
    mod = _load_module()
    runs = _payload(
        _run("Weekly Lane", "failure", run_id=1),
        _run("Weekly Lane", "failure", run_id=2),
    )
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps({"workflow_runs": runs}), encoding="utf-8")
    sweep_path = tmp_path / "sweep.json"
    sweep_path.write_text("", encoding="utf-8")
    status_path = tmp_path / "status.json"
    rc = mod.main(
        [
            "--runs-file",
            str(runs_path),
            "--sweep-errors",
            str(sweep_path),
            "--status",
            str(status_path),
        ]
    )
    assert rc == 0
    doc = json.loads(status_path.read_text(encoding="utf-8"))
    assert doc["alert"] is True
    assert doc["close_allowed"] is False


@pytest.mark.parametrize(
    ("field", "other"), [("event", "push"), ("status", "in_progress")]
)
def test_genuine_non_scheduled_or_in_progress_run_is_still_ignored(
    field: str, other: str
) -> None:
    """Valid non-scheduled or in-progress runs remain ignored cleanly."""
    mod = _load_module()
    run = _run("Weekly Lane", "failure", run_id=1)
    run[field] = other
    assert mod.scheduled_failure_streaks([run], min_streak=1) == []


# --- first-error attribution (issue #17354) ---------------------------------

_JOB_BASE: dict[str, Any] = {
    "id": 1,
    "run_id": 5,
    "name": "code-quality",
    "conclusion": "failure",
    "html_url": "https://github.com/o/r/actions/runs/5/job/1",
    "steps": [
        {"number": 1, "name": "Checkout", "conclusion": "success"},
        {"number": 2, "name": "MyPy Strict (src/api)", "conclusion": "failure"},
    ],
}


def _job(**changes: Any) -> dict[str, Any]:
    """Build one Actions job record shaped like the ``runs/{id}/jobs`` payload.

    Deep-copied: a test that forges a step verdict must not reach the shared base
    and quietly redefine what every later ``_job()`` means.
    """
    return {**deepcopy(_JOB_BASE), **changes}


def _broken(**changes: Any) -> dict[str, Any]:
    """Return a job record with one field deliberately unusable."""
    return {**deepcopy(_JOB_BASE), "steps": [], **changes}


def _streaks(mod: Any) -> list[Any]:
    """The smallest alerting streak: two red scheduled runs of one lane."""
    return mod.scheduled_failure_streaks(
        _payload(
            _run("Weekly Lane", "failure", run_id=5),
            _run("Weekly Lane", "failure", run_id=4),
        ),
        min_streak=2,
    )


def _write_runs(tmp_path: Path) -> Path:
    """Write the swept run payload the streaks above came from."""
    path = tmp_path / "runs.json"
    path.write_text(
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
    return path


def test_the_cause_is_the_first_failing_step_of_the_earliest_failing_job() -> None:
    """A red scheduled run must name its cause, not only its run id."""
    mod = _load_module()
    causes = mod.first_errors(
        [
            _job(
                id=20,
                name="quality-gate",
                steps=[
                    {"number": 3, "name": "Aggregate results", "conclusion": "failure"}
                ],
            ),
            _job(
                id=10,
                steps=[
                    {"number": 22, "name": "MyPy Baseline", "conclusion": "success"},
                    {"number": 24, "name": "Later red", "conclusion": "failure"},
                    {
                        "number": 23,
                        "name": "MyPy Strict (src/api)",
                        "conclusion": "failure",
                    },
                ],
            ),
        ]
    )
    assert causes[5].job_name == "code-quality"
    assert causes[5].step_name == "MyPy Strict (src/api)"


def test_a_job_level_failure_without_a_failing_step_is_still_attributed() -> None:
    mod = _load_module()
    assert mod.first_errors([_job(steps=[])])[5].step_name is None


def test_a_successful_job_is_not_reported_as_the_cause() -> None:
    mod = _load_module()
    with pytest.raises(KeyError):
        mod.first_errors([_job(conclusion="success")])[5]


def test_the_same_job_swept_twice_is_attributed_once() -> None:
    mod = _load_module()
    causes = mod.first_errors([_job(), _job()])
    assert causes[5].step_name == "MyPy Strict (src/api)"


def test_a_conflicting_duplicate_of_one_job_fails_closed() -> None:
    mod = _load_module()
    with pytest.raises(ValueError, match="Conflicting records"):
        mod.first_errors([_job(), _job(name="other")])


def test_forged_job_conclusion_recomputes_the_cause() -> None:
    """The attribution is recomputed from the payload, never cached."""
    mod = _load_module()
    records = [_job()]
    assert mod.first_errors(records)[5].step_name == "MyPy Strict (src/api)"
    records[0]["steps"][1]["conclusion"] = "success"
    # The job is still red, so it stays attributed -- at job level, because no
    # step claims the failure any more.
    assert mod.first_errors(records)[5].step_name is None
    records[0]["conclusion"] = "success"
    assert mod.first_errors(records) == {}


@pytest.mark.parametrize(
    "record",
    [
        {k: v for k, v in _JOB_BASE.items() if k != "run_id"},
        _broken(run_id=0),
        _broken(run_id=True),
        _broken(name=" "),
        _broken(conclusion="Failure"),
        _broken(steps={}),
        _broken(steps=[{"number": 1, "name": "x", "conclusion": "bogus"}]),
        _broken(steps=[{"number": 1, "name": True, "conclusion": "failure"}]),
        _broken(steps=[{"number": 0, "name": "x", "conclusion": "failure"}]),
    ],
)
def test_a_malformed_job_record_fails_closed(record: dict[str, Any]) -> None:
    """A cause the watcher cannot read is unknown, never a guess (#17354)."""
    mod = _load_module()
    with pytest.raises((TypeError, ValueError)):
        mod.first_errors([record])


def test_load_job_records_accepts_the_swept_payload_shapes() -> None:
    """The workflow sweeps ``--jq '.jobs[]'`` per run, which streams JSON lines."""
    mod = _load_module()
    stream = "\n".join(
        [json.dumps(_job(id=1)), json.dumps({"jobs": [_job(id=2, run_id=6)]})]
    )
    assert [record["id"] for record in mod.load_job_records(stream)] == [1, 2]


def test_load_job_records_rejects_a_payload_without_jobs() -> None:
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.load_job_records("[]")


def test_the_streak_carries_the_cause_of_the_run_it_links() -> None:
    """The alert links the run a drain has to read, so that one is attributed."""
    mod = _load_module()
    (streak,) = mod.attach_causes(
        _streaks(mod),
        mod.first_errors(
            [_job(run_id=4, id=1, name="older"), _job(run_id=5, id=2, name="newest")]
        ),
    )
    assert streak.latest_run_id == 5
    assert streak.cause is not None
    assert streak.cause.job_name == "newest"


def test_report_names_the_cause_and_never_leaves_it_blank() -> None:
    mod = _load_module()
    streaks = mod.attach_causes(_streaks(mod), mod.first_errors([_job()]))
    assert "MyPy Strict (src/api)" in mod.render_report(streaks, min_streak=2)


def test_an_unattributed_streak_says_so_instead_of_staying_silent() -> None:
    """Silence about an unread job list must not read as "nothing is wrong"."""
    mod = _load_module()
    streaks = _streaks(mod)
    assert streaks[0].cause is None
    assert "not attributed" in mod.render_report(streaks, min_streak=2)


def test_annotations_carry_the_cause(capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_module()
    streaks = mod.attach_causes(_streaks(mod), mod.first_errors([_job()]))
    mod._emit_annotations(streaks, min_streak=2)
    assert "MyPy Strict (src/api)" in capsys.readouterr().out


def test_a_forged_cause_is_rejected_by_the_reporter() -> None:
    mod = _load_module()
    forged = mod.FailureStreak(
        workflow="Weekly Lane",
        consecutive_failures=2,
        latest_run_id=5,
        latest_html_url="https://github.com/o/r/actions/runs/5",
        earliest_created_at="2026-12-05T02:00:00Z",
        cause=mod.StreakCause(job_name=" ", step_name=None, job_html_url="u"),
    )
    with pytest.raises(ValueError):
        mod.render_report([forged], min_streak=2)


@pytest.mark.parametrize("causes", [{5: {"job_name": "code-quality"}}, {99: "no"}])
def test_attach_causes_refuses_an_unusable_cause(causes: Any) -> None:
    """Both the linked and the spare entries are re-checked, not passed through."""
    mod = _load_module()
    with pytest.raises((TypeError, ValueError)):
        mod.attach_causes(_streaks(mod), causes)


def test_a_cause_swept_for_a_run_that_no_longer_alerts_is_ignored() -> None:
    mod = _load_module()
    streaks = mod.attach_causes(_streaks(mod), {99: mod.StreakCause("j", "s", "u")})
    assert streaks[0].cause is None


def test_main_attributes_the_cause_end_to_end(tmp_path: Path) -> None:
    mod = _load_module()
    jobs_path = tmp_path / "jobs.jsonl"
    jobs_path.write_text(json.dumps(_job()), encoding="utf-8")
    report_path = tmp_path / "report.md"
    status_path = tmp_path / "status.json"
    code = mod.main(
        [
            "--runs-file",
            str(_write_runs(tmp_path)),
            "--jobs-file",
            str(jobs_path),
            "--report",
            str(report_path),
            "--status",
            str(status_path),
        ]
    )
    assert code == 0
    assert "MyPy Strict (src/api)" in report_path.read_text(encoding="utf-8")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["workflows"][0]["first_error"] == {
        "job": "code-quality",
        "step": "MyPy Strict (src/api)",
    }


def test_main_fails_closed_on_an_unreadable_jobs_file(tmp_path: Path) -> None:
    mod = _load_module()
    assert (
        mod.main(
            [
                "--runs-file",
                str(_write_runs(tmp_path)),
                "--jobs-file",
                str(tmp_path / "nope"),
            ]
        )
        == 2
    )


def test_a_garbled_jobs_payload_costs_only_the_cause(tmp_path: Path) -> None:
    """A red watchdog would bury the streak it exists to report (#17354)."""
    mod = _load_module()
    jobs_path = tmp_path / "jobs.jsonl"
    jobs_path.write_text(json.dumps(_broken(conclusion="Failure")), encoding="utf-8")
    report_path = tmp_path / "report.md"
    code = mod.main(
        [
            "--runs-file",
            str(_write_runs(tmp_path)),
            "--jobs-file",
            str(jobs_path),
            "--report",
            str(report_path),
        ]
    )
    assert code == 0
    assert "not attributed" in report_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "record",
    [
        _broken(conclusion=[]),
        _broken(conclusion={}),
        _broken(conclusion=42),
        _broken(conclusion=True),
        _broken(steps=[{"number": 1, "name": "x", "conclusion": []}]),
        _broken(steps=[{"number": 1, "name": "x", "conclusion": {}}]),
    ],
)
def test_a_non_string_job_conclusion_costs_only_the_cause(
    tmp_path: Path, record: dict[str, Any]
) -> None:
    """Unhashable/non-string conclusions degrade attribution, never crash it."""
    mod = _load_module()
    with pytest.raises(ValueError, match="conclusion"):
        mod.first_errors([record])
    jobs_path = tmp_path / "jobs.jsonl"
    jobs_path.write_text(json.dumps(record), encoding="utf-8")
    report_path = tmp_path / "report.md"
    code = mod.main(
        [
            "--runs-file",
            str(_write_runs(tmp_path)),
            "--jobs-file",
            str(jobs_path),
            "--report",
            str(report_path),
        ]
    )
    assert code == 0
    assert "not attributed" in report_path.read_text(encoding="utf-8")


def test_workflow_collects_the_cause_of_each_streaking_run() -> None:
    """The attribution must be wired, not an unwired seam (#17354)."""
    text = _WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "--jobs-file" in text
    assert "/jobs" in text


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="runs the workflow's bash step",
)
def test_a_failed_job_sweep_costs_only_its_own_lane_and_reports_once(
    tmp_path: Path,
) -> None:
    """``gh api`` prints its error body on stdout; it must not reach the payload."""
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["watch-scheduled-failures"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "evaluate")
    runs = [
        {
            "id": run_id,
            "name": name,
            "event": "schedule",
            "status": "completed",
            "conclusion": "failure",
            "created_at": f"2026-12-{day}T00:00:00Z",
            "html_url": f"https://example.invalid/runs/{run_id}",
        }
        for run_id, name, day in (
            (11, "Lane A", "01"),
            (12, "Lane A", "02"),
            (21, "Lane B", "01"),
            (22, "Lane B", "02"),
        )
    ]
    (tmp_path / "scheduled_runs.jsonl").write_text(
        "".join(json.dumps(run) + "\n" for run in runs), encoding="utf-8"
    )
    (tmp_path / "sweep_errors.txt").write_text("", encoding="utf-8")
    (tmp_path / "scripts").symlink_to(_REPO_ROOT / "scripts")
    job = {
        "id": 1,
        "run_id": 12,
        "html_url": "https://example.invalid/jobs/1",
        "name": "build",
        "conclusion": "failure",
        "steps": [{"number": 1, "name": "compile", "conclusion": "failure"}],
    }
    fake_gh = tmp_path / "bin" / "gh"
    fake_gh.parent.mkdir()
    fake_gh.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        f"  */runs/12/jobs*) echo '{json.dumps(job)}' ;;\n"
        """  *) echo '{"message": "Not Found"}'; exit 1 ;;\n"""
        "esac\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    summary = tmp_path / "summary.md"
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(fake_gh.parent), os.environ["PATH"]]),
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_OUTPUT": str(tmp_path / "output.txt"),
    }

    result = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    report = (tmp_path / "scheduled_failure_report.md").read_text(encoding="utf-8")
    assert "`build` / `compile`" in report
    assert summary.read_text(encoding="utf-8") == report
    assert result.stdout.count("::warning title=Scheduled failure streak::") == 2
