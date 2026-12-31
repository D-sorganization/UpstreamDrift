"""Workflow contract for ci-requires-opensim.yml (#13571 / UD-CI-002)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.classify_ci_changes import load_lane_config, should_run_opensim_lane

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github/workflows/ci-requires-opensim.yml"
CONFIG_PATH = REPO_ROOT / "scripts/config/ci_opensim_path_patterns.json"
OPENSIM_LABEL = "ci:opensim"
UNRELATED_LABEL = "claim:codex"


def _only_opensim_label_events_start_classifier(condition: str) -> None:
    """Unrelated ``labeled`` events must not run classify-changes (#13638)."""
    assert "github.event.action != 'labeled'" in condition
    assert f"github.event.label.name == '{OPENSIM_LABEL}'" in condition


def _load() -> dict[str | bool, Any]:
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _triggers(data: dict[str | bool, Any]) -> dict[str, Any]:
    # PyYAML can read the workflow key "on" as boolean True.
    triggers = data.get("on", data.get(True, {}))
    assert isinstance(triggers, dict)
    return triggers


class TestOpenSimWorkflowTriggers:
    def test_pull_request_has_no_path_filter(self) -> None:
        """Path gating lives in classify-changes, not on pull_request (#13571)."""
        pr = _triggers(_load())["pull_request"]
        assert "paths" not in pr
        assert "paths-ignore" not in pr
        assert "labeled" in pr["types"]

    def test_nightly_schedule_and_dispatch_present(self) -> None:
        on = _triggers(_load())
        assert on["schedule"]
        assert "workflow_dispatch" in on

    def test_no_merge_group_trigger(self) -> None:
        assert "merge_group" not in _triggers(_load())

    def test_main_push_post_merge_signal_retained(self) -> None:
        on = _triggers(_load())
        assert on["push"]["branches"] == ["main"]


class TestOpenSimUnrelatedLabelGating:
    """#13638: unrelated ``labeled`` events must not allocate classification."""

    def test_unrelated_label_skips_classifier_job(self) -> None:
        condition = _load()["jobs"]["classify-changes"]["if"]
        _only_opensim_label_events_start_classifier(condition)

    def test_ci_opensim_label_event_still_classifies(self) -> None:
        condition = _load()["jobs"]["classify-changes"]["if"]
        _only_opensim_label_events_start_classifier(condition)
        config = load_lane_config(CONFIG_PATH)
        decision = should_run_opensim_lane(
            event_name="pull_request",
            changed_files=("docs/only.md",),
            labels=(OPENSIM_LABEL,),
            config=config,
        )
        assert decision.run is True
        assert decision.reason == "label"

    def test_synchronize_while_labeled_not_blocked_by_label_guard(self) -> None:
        condition = _load()["jobs"]["classify-changes"]["if"]
        assert "github.event.action != 'labeled'" in condition
        config = load_lane_config(CONFIG_PATH)
        decision = should_run_opensim_lane(
            event_name="pull_request",
            changed_files=("src/tools/foo.py",),
            labels=(OPENSIM_LABEL, UNRELATED_LABEL),
            config=config,
        )
        assert decision.run is True

    def test_opened_and_synchronize_still_classify_paths(self) -> None:
        condition = _load()["jobs"]["classify-changes"]["if"]
        _only_opensim_label_events_start_classifier(condition)
        config = load_lane_config(CONFIG_PATH)
        path_decision = should_run_opensim_lane(
            event_name="pull_request",
            changed_files=("src/engines/physics_engines/opensim/python/foo.py",),
            labels=(),
            config=config,
        )
        assert path_decision.run is True
        doc_decision = should_run_opensim_lane(
            event_name="pull_request",
            changed_files=("docs/plans/foo.md",),
            labels=(),
            config=config,
        )
        assert doc_decision.run is False

    def test_non_pr_events_keep_classifier(self) -> None:
        condition = _load()["jobs"]["classify-changes"]["if"]
        assert "!github.event.pull_request" in condition
        config = load_lane_config(CONFIG_PATH)
        for event in ("push", "schedule", "workflow_dispatch"):
            decision = should_run_opensim_lane(
                event_name=event,
                changed_files=(),
                labels=(),
                config=config,
            )
            assert decision.run is True

    def test_fork_prs_still_excluded_before_label_guard(self) -> None:
        condition = _load()["jobs"]["classify-changes"]["if"]
        assert "head.repo.full_name == github.repository" in condition
        _only_opensim_label_events_start_classifier(condition)

    def test_unrelated_label_classifier_guard_not_on_pick_runner(self) -> None:
        pick_if = _load()["jobs"]["pick-runner"]["if"]
        assert "github.event.action != 'labeled'" not in pick_if


class TestOpenSimJobLevelGating:
    def test_classifier_job_feeds_heavy_lane(self) -> None:
        jobs = _load()["jobs"]
        assert "classify-changes" in jobs
        classify = jobs["classify-changes"]
        assert "outputs" in classify
        assert "run" in classify["outputs"]

        pick = jobs["pick-runner"]["if"]
        assert "needs.classify-changes.outputs.run == 'true'" in pick

        opensim = jobs["requires-opensim"]["if"]
        assert "needs.classify-changes.outputs.run != 'true'" in opensim
        assert "needs.pick-runner.result == 'success'" in opensim

    def test_doc_only_pr_classifier_skips_lane(self) -> None:
        config = load_lane_config(CONFIG_PATH)
        decision = should_run_opensim_lane(
            event_name="pull_request",
            changed_files=("docs/plans/foo.md",),
            labels=(),
            config=config,
        )
        assert decision.run is False

    def test_labeled_pr_outside_paths_still_runs(self) -> None:
        config = load_lane_config(CONFIG_PATH)
        decision = should_run_opensim_lane(
            event_name="pull_request",
            changed_files=("src/api/routes/health.py",),
            labels=(OPENSIM_LABEL,),
            config=config,
        )
        assert decision.run is True
        assert decision.reason == "label"

    def test_synchronize_while_labeled_matches_label_reason(self) -> None:
        config = load_lane_config(CONFIG_PATH)
        decision = should_run_opensim_lane(
            event_name="pull_request",
            changed_files=("docs/only.md",),
            labels=(OPENSIM_LABEL,),
            config=config,
        )
        assert decision.run is True

    def test_heavy_steps_guarded_when_lane_skipped(self) -> None:
        steps = _load()["jobs"]["requires-opensim"]["steps"]
        models = next(
            s for s in steps if s.get("name") == "Fetch OpenSim Rajagopal body model"
        )
        assert "needs.classify-changes.outputs.run == 'true'" in str(
            models.get("if", "")
        )

    def test_skip_step_reports_success_for_required_check(self) -> None:
        steps = _load()["jobs"]["requires-opensim"]["steps"]
        skip = next(s for s in steps if "Skip OpenSim lane" in str(s.get("name", "")))
        assert skip
        assert "needs.classify-changes.outputs.run != 'true'" in str(skip.get("if", ""))

    def test_workflow_path_list_matches_config_fixture(self) -> None:
        config = load_lane_config(CONFIG_PATH)
        workflow_text = WORKFLOW.read_text(encoding="utf-8")
        assert "src/shared/python/physics/**" in json.dumps(config.path_globs)
        assert "classify_ci_changes.py" in workflow_text

    def test_regression_policy_documented_in_workflow(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        assert "nightly" in text.lower()
        assert "@core" in text or "core" in text.lower()
        assert "24" in text

    def test_lightweight_jobs_reuse_reversible_dispatch_policy(self) -> None:
        jobs = _load()["jobs"]
        route = jobs["pick-runner"]["runs-on"]
        assert "!github.event.repository.private" in route
        assert "vars.CI_RUNNER_MODE != 'local'" in route
        assert jobs["classify-changes"]["runs-on"] == route
        assert jobs["report-nightly"]["runs-on"] == "d-sorg-fleet-docker"
        real_route = jobs["requires-opensim"]["runs-on"]
        assert "needs.classify-changes.outputs.run == 'true'" in real_route
        assert "needs.pick-runner.outputs.runner" in real_route
        assert route.removeprefix("${{").removesuffix("}}").strip() in real_route
        assert "runner=d-sorg-fleet-docker" in jobs["pick-runner"]["steps"][0]["run"]
        for name in ("classify-changes", "pick-runner", "requires-opensim"):
            assert "head.repo.full_name == github.repository" in jobs[name]["if"]

    def test_failed_diff_never_reports_skip(self, tmp_path: Path) -> None:
        steps = _load()["jobs"]["classify-changes"]["steps"]
        script = next(step["run"] for step in steps if step.get("id") == "classify")
        bindir = tmp_path / "bin"
        bindir.mkdir()
        for name, body in {
            "git": "exit 73",
            "python3": 'touch "$CLASSIFIER_CALLED"',
        }.items():
            command = bindir / name
            command.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
            command.chmod(0o755)
        called = tmp_path / "called"
        output = tmp_path / "output"
        result = subprocess.run(
            ["bash", "-c", script],
            env={
                **os.environ,
                "PATH": f"{bindir}:{os.environ['PATH']}",
                "GITHUB_OUTPUT": str(output),
                "EVENT_NAME": "pull_request",
                "BASE_REF": "missing",
                "PR_LABELS": "",
                "CLASSIFIER_CALLED": str(called),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 73
        assert not called.exists()
        assert not output.exists() or "run=false" not in output.read_text()

    def test_pytest_step_adjudicates_ci_lane_quarantine(self) -> None:
        steps = _load()["jobs"]["requires-opensim"]["steps"]
        pytest_step = next(
            s for s in steps if s.get("name") == "Run requires_opensim tests"
        )
        body = str(pytest_step.get("run", ""))
        assert "scripts.ci.ci_lane_quarantine" in body
        assert "ci-requires-opensim.yml" in body
        assert "Smoke squat joint-reaction acceleration gate" in {
            s.get("name") for s in steps
        }

    def test_classify_changes_checkout_avoids_full_fetch(self) -> None:
        """classify-changes checkout must avoid full-history all-ref fetch (#14429)."""
        job = _load()["jobs"]["classify-changes"]
        checkout_steps = [
            s for s in job["steps"] if "actions/checkout" in s.get("uses", "")
        ]
        assert len(checkout_steps) == 1
        fetch_depth = checkout_steps[0].get("with", {}).get("fetch-depth")
        assert fetch_depth == 1, (
            "fetch-depth must be shallow (1) to prevent checkout hang"
        )
        classify_step = next(
            step["run"] for step in job["steps"] if step.get("id") == "classify"
        )
        assert 'git fetch --no-tags --depth=1 origin "${BASE_REF}"' in classify_step
        assert (
            'changed_paths=$(git diff --name-only "origin/${BASE_REF}" HEAD)'
            in classify_step
        )


_SMOKE = "test_headless_lift_video_render_smoke"
_MODULE = "tests.unit.lifting.test_opensim_lift_video"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("", False),
        (f'<testcase classname="other" name="{_SMOKE}"/>', False),
        (
            f'<testcase classname="{_MODULE}" name="{_SMOKE}"><skipped/></testcase>',
            False,
        ),
        (
            f'<testcase classname="{_MODULE}" name="{_SMOKE}"><failure/></testcase>',
            False,
        ),
        (f'<testcase classname="{_MODULE}" name="{_SMOKE}"/>', True),
    ],
)
def test_opensim_requires_real_render_result(
    tmp_path: Path, case: str, expected: bool
) -> None:
    """Run the workflow's actual report check with another successful test."""
    steps = _load()["jobs"]["requires-opensim"]["steps"]
    body = next(
        s["run"] for s in steps if s.get("name") == "Run requires_opensim tests"
    )
    check = body.split("<<'PY'\n")[-1].split("\nPY")[0]
    report = tmp_path / "results.xml"
    report.write_text(f'<testsuite><testcase name="other"/>{case}</testsuite>')
    result = subprocess.run(
        [sys.executable, "-", str(report)],
        input=check,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == (0 if expected else 1), result.stderr
    if not expected:
        assert _SMOKE in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Linux fleet image")
def test_opensim_stages_missing_capture_tools(tmp_path: Path) -> None:
    steps = _load()["jobs"]["requires-opensim"]["steps"]
    before_tests = steps[
        : next(
            i
            for i, s in enumerate(steps)
            if s.get("name") == "Run requires_opensim tests"
        )
    ]
    setup = next((s for s in before_tests if s.get("id") == "capture-tools"), None)
    assert setup is not None
    assert setup["if"] == "needs.classify-changes.outputs.run == 'true'"
    # Simulate the fleet image with Xvfb but neither capture client.
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("mkdir", "mktemp", "cp", "install"):
        (tools / name).symlink_to(Path("/usr/bin") / name)
    for name, body in {
        "xvfb-run": "exit 0",
        "xauth": "exit 0",
        "apt-get": """for arg do
          case "$arg" in x11-apps|x11-utils) : > "$arg.deb";; esac
        done""",
        "dpkg-deb": """mkdir -p "$3/usr/bin"
        case "$2" in
        *x11-apps*) name=xwd;;
        *x11-utils*) name=xwininfo;;
        *) exit 2;;
        esac
        cp "$0" "$3/usr/bin/$name" """,
    }.items():
        tool = tools / name
        tool.write_text("#!/bin/sh\n" + body + "\n")
        tool.chmod(0o755)
    output = tmp_path / "path"
    subprocess.run(
        ["/bin/bash", "-ec", setup["run"]],
        cwd=REPO_ROOT,
        check=True,
        env={
            "PATH": str(tools),
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_PATH": str(output),
        },
    )
    for client in ("xwd", "xwininfo"):
        assert os.access(Path(output.read_text().strip()) / client, os.X_OK)
