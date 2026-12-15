"""Tests for the report-only suite-marker baseline tracker (issue #16611).

The tracker consumes the ``[suite-markers:report-only]`` line emitted by
``tests/conftest.py`` during collection, records the unmarked count against
the committed baseline, and (once the #16552 shadow pilot has landed) makes
pytest collection errors a hard failure instead of a silent report.
"""

from __future__ import annotations

import pytest

from scripts.ci.track_suite_marker_baseline import (
    BaselineVerdict,
    classify_collection,
    main,
    parse_report_only_count,
    render_summary,
)
from tests.support.suite_markers import collection_errors_hard_fail

pytestmark = pytest.mark.unit

_REPORT_ONLY_LINE = (
    "[suite-markers:report-only] 42 collected test(s) carry no suite marker "
    "(one of ['integration', 'unit']); see issue #7158."
)


def test_parse_report_only_count_reads_unmarked_count() -> None:
    output = f"collected 10 items\n{_REPORT_ONLY_LINE}\n"
    assert parse_report_only_count(output) == 42


def test_parse_report_only_count_rejects_enforced_line() -> None:
    enforced = _REPORT_ONLY_LINE.replace("report-only", "ENFORCED")
    with pytest.raises(ValueError, match="report-only"):
        parse_report_only_count(enforced)


def test_parse_report_only_count_rejects_missing_line() -> None:
    with pytest.raises(ValueError, match="report-only"):
        parse_report_only_count("collected 3 items\n")


def test_classify_collection_report_only_never_fails_on_unmarked() -> None:
    verdict = classify_collection(exit_code=0, unmarked_count=42, hard_fail=False)
    assert verdict == BaselineVerdict(
        mode="report-only",
        unmarked_count=42,
        baseline_count=None,
        collection_exit_code=0,
        hard_fail=False,
        should_fail=False,
        reason="collection clean; unmarked tests tracked against baseline",
    )


def test_classify_collection_hard_fails_on_collection_error_when_flipped() -> None:
    verdict = classify_collection(exit_code=2, unmarked_count=42, hard_fail=True)
    assert verdict.should_fail is True
    assert verdict.mode == "report-only"
    assert "hard-fail" in verdict.reason


def test_classify_collection_reports_error_without_flipping() -> None:
    verdict = classify_collection(exit_code=2, unmarked_count=0, hard_fail=False)
    assert verdict.should_fail is False
    assert "report-only" in verdict.reason


def test_classify_collection_rejects_negative_exit_code() -> None:
    with pytest.raises(ValueError, match="exit_code"):
        classify_collection(exit_code=-1, unmarked_count=0, hard_fail=True)


def test_classify_collection_rejects_negative_unmarked_count() -> None:
    with pytest.raises(ValueError, match="unmarked_count"):
        classify_collection(exit_code=0, unmarked_count=-1, hard_fail=True)


def test_render_summary_names_mode_count_and_baseline() -> None:
    verdict = classify_collection(
        exit_code=0, unmarked_count=42, hard_fail=True, baseline_count=40
    )
    summary = render_summary(verdict)
    assert "[suite-markers:report-only]" in summary
    assert "unmarked=42" in summary
    assert "baseline=40" in summary
    assert "drift=+2" in summary


def test_collection_errors_hard_fail_flag_reads_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UD_HARD_FAIL_COLLECTION_ERRORS", raising=False)
    assert collection_errors_hard_fail() is False
    monkeypatch.setenv("UD_HARD_FAIL_COLLECTION_ERRORS", "1")
    assert collection_errors_hard_fail() is True
    monkeypatch.setenv("UD_HARD_FAIL_COLLECTION_ERRORS", "0")
    assert collection_errors_hard_fail() is False


def test_main_hard_fail_returns_one_on_collection_error(tmp_path) -> None:  # type: ignore[no-untyped-def]
    captured = tmp_path / "collect.txt"
    captured.write_text(_REPORT_ONLY_LINE + "\n", encoding="utf-8")
    rc = main(
        [
            "--collect-output",
            str(captured),
            "--pytest-exit-code",
            "2",
            "--hard-fail-collection-errors",
        ]
    )
    assert rc == 1


def test_main_report_only_returns_zero_despite_unmarked(tmp_path) -> None:  # type: ignore[no-untyped-def]
    captured = tmp_path / "collect.txt"
    captured.write_text(_REPORT_ONLY_LINE + "\n", encoding="utf-8")
    rc = main(["--collect-output", str(captured), "--pytest-exit-code", "0"])
    assert rc == 0


def test_main_zero_unmarked_clean_collection_passes_without_line(tmp_path) -> None:  # type: ignore[no-untyped-def]
    captured = tmp_path / "collect.txt"
    captured.write_text("collected 3 items\n", encoding="utf-8")
    rc = main(["--collect-output", str(captured), "--pytest-exit-code", "0"])
    assert rc == 0


def test_main_missing_line_with_collection_error_fails(tmp_path) -> None:  # type: ignore[no-untyped-def]
    captured = tmp_path / "collect.txt"
    captured.write_text("ERROR collecting test_x.py\n", encoding="utf-8")
    rc = main(
        [
            "--collect-output",
            str(captured),
            "--pytest-exit-code",
            "2",
            "--hard-fail-collection-errors",
        ]
    )
    assert rc == 1


def test_workflow_tracks_report_only_baseline_and_hard_fails() -> None:
    from pathlib import Path

    workflow = (
        Path(__file__).resolve().parents[3]
        / ".github"
        / "workflows"
        / "suite-markers-baseline.yml"
    )
    text = workflow.read_text(encoding="utf-8")
    assert "merge_group" in text
    assert "pull_request" in text
    assert "[suite-markers:report-only]" in text
    assert "track_suite_marker_baseline.py" in text
    assert "UD_HARD_FAIL_COLLECTION_ERRORS" in text
    assert (
        "continue-on-error: true"
        not in text.split("track_suite_marker_baseline")[0].split("- name:")[-1]
    )


def test_workflow_installs_ubuntu_system_dependencies_before_collecting() -> None:
    """Collection imports PyQt6.QtGui, which links libEGL.so.1.

    ``ubuntu-latest`` runners carry no libegl1, so ``pytest --collect-only
    tests/unit`` exits 2 (34 collection errors at run 49048322664) and the
    armed hard-fail flips red on the environment, not on the suite. The
    workflow must run the same canonical system-dependency step as
    ``unit-test-gate`` before the collect step.
    """
    from pathlib import Path

    workflow = (
        Path(__file__).resolve().parents[3]
        / ".github"
        / "workflows"
        / "suite-markers-baseline.yml"
    )
    text = workflow.read_text(encoding="utf-8")
    assert "scripts/ci/install_ubuntu_dependencies.sh" in text
    assert text.index("install_ubuntu_dependencies.sh") < text.index(
        "--collect-only"
    ), "system deps must be installed before pytest collects tests/unit"


def test_workflow_materialises_pinned_tools_and_scopes_concurrency_by_event() -> None:
    """The install needs vendor/ud-tools; merge_group must not share a group.

    Without the pinned Tools package roots ``build_hooks.py`` skips their
    force-includes for the editable install, so Tools-backed imports die in
    the lane (#16701), and CI checkouts skip submodules. The concurrency
    group must also include ``github.event_name`` so a merge_group run is
    never cancelled by a pull_request run on the same ref
    (UD-CI-032, ``scripts/ci/audit_workflow_cancellation_semantics.py``).
    """
    from pathlib import Path

    workflow = (
        Path(__file__).resolve().parents[3]
        / ".github"
        / "workflows"
        / "suite-markers-baseline.yml"
    )
    text = workflow.read_text(encoding="utf-8")
    assert "uses: ./.github/actions/fetch-pinned-tools" in text

    concurrency = text.split("concurrency:", 1)[1].split("\njobs:", 1)[0]
    group_line = next(
        line for line in concurrency.splitlines() if line.strip().startswith("group:")
    )
    assert "github.event_name" in group_line
