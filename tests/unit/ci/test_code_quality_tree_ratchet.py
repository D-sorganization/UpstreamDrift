"""Scheduled code-quality tree audit is a count-ratchet, not zero-tolerance (#17077).

The weekly CI Standard run reaches the ``Code Quality Check`` step for the
first time since #15806 removed its masking (the earlier scheduled streak all
died on the mypy steps before it). On ``schedule``/``workflow_dispatch`` the
runner audits the whole tree with zero tolerance, and the tree carries 13,511
legacy findings (dispatched run 51513269633, 2026-12-24, verified identical
locally), so that gate can never pass and keeps the streak alive no matter
what any PR changes.

The fix follows the repo's own precedent (``run_full_mypy_baseline.py``): a
checked-in, accountable baseline. The tree audit compares parsed findings
against ``scripts/config/code_quality_baseline.json`` and fails on any new
finding, any stale baseline entry, and any malformed baseline — it never
masks the checker's status into silence. The audit scope reuses the runner's
own product doctrine: the test corpus (which embeds the banned strings it
asserts on, see ``is_product_python``) and the byte-locked ``vendor/`` Tools
tree (which the checker itself exempts via ``_is_pinned_tools_child_copy``)
are not UpstreamDrift product code and are excluded.

The audit tests use stub findings. A regression check runs the real checker
on two previously stale scripts without scanning the full tree.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

# Assembled so the CI placeholder grep does not read fixtures as real markers.
MARKER_T = "TO" + "DO placeholder found"
MARKER_F = "FIX" + "ME placeholder found"

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "scripts" / "ci" / "run_code_quality_check.py"
BASELINE = ROOT / "scripts" / "config" / "code_quality_baseline.json"


def _load_runner(name: str):  # noqa: ANN202 - module-under-test loader
    """Import the quality runner from its file path under a unique module name."""
    spec = importlib.util.spec_from_file_location(name, RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve ``__module__`` through sys.modules at first use.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_stub(path: Path, output: str, returncode: int = 1) -> Path:
    """Write a stub checker emitting ``output`` on stderr and exiting ``returncode``."""
    source = (
        f"import sys\nsys.stderr.write({output!r})\nraise SystemExit({returncode})\n"
    )
    path.write_text(source, encoding="utf-8")
    return path


def _stub_findings_output(findings: list[tuple[str, int, str]]) -> str:
    """Render checker-shaped stderr from ``(path, line, message)`` tuples."""
    chunks: list[str] = []
    by_path: dict[str, list[tuple[int, str]]] = {}
    for path, line, message in findings:
        by_path.setdefault(path, []).append((line, message))
    for path, rows in by_path.items():
        chunks.append(f"{path}:\n")
        for line, message in rows:
            chunks.append(f"  Line {line}: {message}\n")
            chunks.append("    > some code line\n")
        chunks.append("\n")
    chunks.append("Total issues: 99\n")
    return "".join(chunks)


def _make_baseline(path: Path, entries: dict[tuple[str, str], int]) -> None:
    """Write a valid baseline JSON for the ``{(path, message): count}`` mapping."""
    payload = {
        "schema_version": 1,
        "command": "stub",
        "findings": [f"{p}|{m}|{c}" for (p, m), c in sorted(entries.items())],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ── parse_findings ─────────────────────────────────────────────────


def test_parse_findings_normalizes_paths_and_counts_identical_messages() -> None:
    """Windows separators collapse and repeated templates accumulate a count."""
    runner = _load_runner("qc_ratchet_parse_1")
    output = _stub_findings_output(
        [
            ("src\\api\\x.py", 12, "Function 'fetch_one' missing docstring"),
            ("src/api/x.py", 20, "Function 'fetch_two' missing docstring"),
            ("conftest.py", 144, "Function 'pytest_configure' missing docstring"),
        ]
    )
    assert runner.parse_findings(output) == Counter(
        {
            ("src/api/x.py", "Function <id> missing docstring"): 2,
            ("conftest.py", "Function <id> missing docstring"): 1,
        }
    )


def test_parse_findings_keeps_non_docstring_messages_verbatim() -> None:
    """Unquoted messages are their own identity; code-continuation lines drop."""
    runner = _load_runner("qc_ratchet_parse_2")
    output = _stub_findings_output(
        [
            ("scripts/a.py", 5, MARKER_T),
            ("scripts/a.py", 6, "Ellipsis placeholder"),
        ]
    )
    parsed = runner.parse_findings(output)
    assert parsed[("scripts/a.py", MARKER_T)] == 1
    assert parsed[("scripts/a.py", "Ellipsis placeholder")] == 1
    assert not any("some code line" in msg for _, msg in parsed)


def test_parse_findings_accepts_line_zero_messages() -> None:
    """Read/parse failures print without a line number but still count."""
    runner = _load_runner("qc_ratchet_parse_3")
    parsed = runner.parse_findings("broken.py:\n  Error reading file: boom\n")
    assert parsed == Counter({("broken.py", "Error reading file: boom"): 1})


def test_parse_findings_ignores_summary_and_stray_lines() -> None:
    """The runner must not invent findings from report decoration."""
    runner = _load_runner("qc_ratchet_parse_4")
    assert runner.parse_findings("Total issues: 99\n\n") == Counter()


# ── audit scope ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/api/routes/x.py", True),
        ("scripts/ci/run_code_quality_check.py", True),
        ("conftest.py", True),
        ("docs/guide/tool.py", True),
        ("tests/unit/ci/test_x.py", False),
        ("src/shared/python/model_generation/tests/test_y.py", False),
        ("vendor/ud-tools/src/shared/python/z.py", False),
        ("vendor/anything/else.py", False),
    ],
)
def test_in_audit_scope_follows_product_doctrine(path: str, expected: bool) -> None:
    """The corpus and the byte-locked vendor tree are not product audit scope."""
    runner = _load_runner("qc_ratchet_scope")
    assert runner.in_audit_scope(path) is expected


def test_in_audit_scope_tolerates_windows_separators() -> None:
    """Checker output carries backslashes on Windows."""
    runner = _load_runner("qc_ratchet_scope_win")
    assert not runner.in_audit_scope("tests\\unit\\x.py")
    assert runner.in_audit_scope("src\\api\\y.py")


# ── baseline persistence ───────────────────────────────────────────


def test_load_baseline_rejects_malformed_documents(tmp_path: Path) -> None:
    """Missing keys, bad schema version, and bad entries fail closed."""
    runner = _load_runner("qc_ratchet_load")
    bad = tmp_path / "bad.json"
    for payload in [
        "not json",
        "[]",
        json.dumps({"schema_version": 2, "findings": []}),
        json.dumps({"schema_version": 1, "findings": {"a": 1}}),
        json.dumps({"schema_version": 1, "findings": [{"path": "x.py"}]}),
        json.dumps({"schema_version": 1, "findings": ["no-pipes-here"]}),
        json.dumps({"schema_version": 1, "findings": ["src/a.py|m|notint"]}),
        json.dumps({"schema_version": 1, "findings": ["src/a.py|m|0"]}),
        json.dumps({"schema_version": 1, "findings": ["|m|1"]}),
        json.dumps({"schema_version": 1, "findings": ["src/a.py||1"]}),
        json.dumps({"schema_version": 1, "findings": ["tests/a.py|m|1"]}),
        json.dumps({"schema_version": 1, "findings": ["vendor/a.py|m|1"]}),
    ]:
        bad.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            runner.load_baseline(bad)


def test_write_baseline_roundtrips_sorted_counts(tmp_path: Path) -> None:
    """A written baseline reloads equal and lists one entry per line."""
    runner = _load_runner("qc_ratchet_roundtrip")
    findings = Counter(
        {
            ("src/b.py", "Function <id> missing docstring"): 3,
            ("src/a.py", MARKER_T): 1,
        }
    )
    target = tmp_path / "config" / "code_quality_baseline.json"
    runner.write_baseline(target, findings, command="stub")
    assert runner.load_baseline(target) == findings
    lines = target.read_text(encoding="utf-8").splitlines()
    entry_lines = [line for line in lines if line.strip().strip('",').count("|") == 2]
    assert len(entry_lines) == 2


# ── comparison semantics ───────────────────────────────────────────


def test_compare_reports_added_removed_and_changed_counts() -> None:
    """Exact-count ratchet: any increase is new, any decrease is stale."""
    runner = _load_runner("qc_ratchet_compare")
    baseline = Counter(
        {
            ("src/a.py", MARKER_T): 2,
            ("src/b.py", "Ellipsis placeholder"): 1,
            ("src/gone.py", MARKER_F): 1,
        }
    )
    current = Counter(
        {
            ("src/a.py", MARKER_T): 2,
            ("src/b.py", "Ellipsis placeholder"): 3,
            ("src/new.py", MARKER_T): 1,
        }
    )
    new, stale = runner.compare_to_baseline(current, baseline)
    assert new == Counter(
        {
            ("src/b.py", "Ellipsis placeholder"): 2,
            ("src/new.py", MARKER_T): 1,
        }
    )
    assert stale == Counter({("src/gone.py", MARKER_F): 1})


# ── end-to-end tree audit through main() ───────────────────────────


def _audit(
    tmp_path: Path,
    output: str,
    baseline: Path,
    extra_args: list[str] | None = None,
    returncode: int = 1,
) -> int:
    """Run the runner's tree-audit path against a stub checker."""
    runner = _load_runner(f"qc_ratchet_e2e_{abs(hash((str(baseline), output))) % 997}")
    stub = _write_stub(tmp_path / "stub_checker.py", output, returncode)
    argv = [
        "--event",
        "schedule",
        "--checker",
        str(stub),
        "--baseline",
        str(baseline),
    ]
    argv.extend(extra_args or [])
    return runner.main(argv)


def test_tree_audit_fails_when_findings_exceed_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A new finding reddens the scheduled audit and names the path."""
    baseline = tmp_path / "baseline.json"
    _make_baseline(baseline, {("src/a.py", MARKER_T): 1})
    output = _stub_findings_output(
        [
            ("src/a.py", 3, MARKER_T),
            ("src/b.py", 9, MARKER_T),
        ]
    )
    assert _audit(tmp_path, output, baseline) == 1
    err = capsys.readouterr().err
    assert "new findings" in err
    assert "src/b.py" in err


def test_tree_audit_fails_when_baseline_goes_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Burned-down debt also fails: the baseline must be regenerated."""
    baseline = tmp_path / "baseline.json"
    _make_baseline(
        baseline,
        {
            ("src/a.py", MARKER_T): 1,
            ("src/gone.py", MARKER_F): 1,
        },
    )
    output = _stub_findings_output([("src/a.py", 3, MARKER_T)])
    assert _audit(tmp_path, output, baseline) == 1
    err = capsys.readouterr().err
    assert "stale baseline findings" in err
    assert "src/gone.py" in err


def test_tree_audit_passes_on_matching_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exact match is green and reports the debt count for the sweep log."""
    baseline = tmp_path / "baseline.json"
    findings = {
        ("src/a.py", "Function <id> missing docstring"): 2,
        ("src/b.py", MARKER_T): 1,
    }
    _make_baseline(baseline, findings)
    output = _stub_findings_output(
        [
            ("src/a.py", 3, "Function 'one' missing docstring"),
            ("src/a.py", 8, "Function 'two' missing docstring"),
            ("src/b.py", 9, MARKER_T),
        ]
    )
    assert _audit(tmp_path, output, baseline) == 0
    assert "matched baseline" in capsys.readouterr().out


def test_tree_audit_ignores_out_of_scope_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Corpus/vendor findings never enter the ratchet in either direction."""
    baseline = tmp_path / "baseline.json"
    _make_baseline(baseline, {})
    output = _stub_findings_output(
        [
            ("tests/unit/x/test_y.py", 3, MARKER_T),
            ("vendor/ud-tools/src/z.py", 4, MARKER_F),
        ]
    )
    assert _audit(tmp_path, output, baseline) == 0


def test_tree_audit_clean_status_never_needs_baseline_debt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Checker exit 0 passes even when the committed baseline still lists debt."""
    baseline = tmp_path / "baseline.json"
    _make_baseline(baseline, {("src/a.py", MARKER_T): 1})
    assert _audit(tmp_path, "", baseline, returncode=0) == 0


def test_tree_audit_fails_closed_on_unexplained_checker_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Non-zero status with no parseable findings stays red, never masked."""
    baseline = tmp_path / "baseline.json"
    _make_baseline(baseline, {})
    assert _audit(tmp_path, "", baseline) == 1


def test_update_baseline_writes_current_findings_then_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The regeneration flag records the accountable baseline and re-gates."""
    baseline = tmp_path / "sub" / "code_quality_baseline.json"
    output = _stub_findings_output(
        [
            ("src/a.py", 3, "Function 'one' missing docstring"),
            ("tests/unit/x.py", 7, MARKER_T),
        ]
    )
    rc = _audit(tmp_path, output, baseline, extra_args=["--update-baseline"])
    assert rc == 0
    written = json.loads(baseline.read_text(encoding="utf-8"))
    assert written["findings"] == ["src/a.py|Function <id> missing docstring|1"]
    capsys.readouterr()
    assert _audit(tmp_path, output, baseline) == 0


def test_missing_baseline_file_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tree with debt and no baseline file is red, not silently green."""
    output = _stub_findings_output([("src/a.py", 3, MARKER_T)])
    assert _audit(tmp_path, output, tmp_path / "absent.json") == 1


# ── review-mode invariants (must not regress) ──────────────────────


def test_review_mode_still_gates_on_checker_status_directly(
    tmp_path: Path,
) -> None:
    """Changed-file runs stay zero-tolerance and never read the baseline."""
    stub = _write_stub(tmp_path / "stub.py", "anything\n", returncode=1)
    completed = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--changed-file",
            "src/one.py",
            "--checker",
            str(stub),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert completed.returncode == 1


def test_checked_in_baseline_matches_the_runner_defaults() -> None:
    """The shipped baseline parses and the scope doctrine is not widened by accident."""
    assert BASELINE.is_file(), "scripts/config/code_quality_baseline.json missing"
    runner = _load_runner("qc_ratchet_shipped")
    loaded = runner.load_baseline(BASELINE)
    assert loaded
    for path, _message in loaded:
        assert path.endswith(".py")
        assert runner.in_audit_scope(path), f"{path} must not be baselined"


def test_resolved_script_findings_stay_out_of_scheduled_baseline() -> None:
    """The first two scripts in the #17354 report retired eight findings."""
    runner = _load_runner("qc_ratchet_resolved")
    paths = [
        "scripts/check_document_title_case.py",
        "scripts/run_agent_api_conformance.py",
    ]
    assert runner.run_checker(paths) == 0
    baseline = runner.load_baseline(BASELINE)
    stale = {key: count for key, count in baseline.items() if key[0] in paths}
    assert not stale


def test_step_still_delegates_and_comment_declares_the_ratchet() -> None:
    """The workflow step keeps delegating and documents the new semantics."""
    workflow = (ROOT / ".github" / "workflows" / "ci-standard.yml").read_text(
        encoding="utf-8"
    )
    assert "run_code_quality_check.py" in workflow
    assert "baseline ratchet" in workflow
