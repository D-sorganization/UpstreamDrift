"""Tests for the changed-file architecture budget guard."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from scripts.ci import check_architecture_budget as mod


def test_analyze_python_file_reports_long_function_and_parameter_count(
    tmp_path: Path,
) -> None:
    source = "\n".join(
        [
            "def acceptable(a, b):",
            "    return a + b",
            "",
            "def too_large(a, b, c, d):",
            "    total = 0",
            "    total += a",
            "    total += b",
            "    total += c",
            "    total += d",
            "    return total",
        ]
    )
    path = tmp_path / "module.py"
    path.write_text(source, encoding="utf-8")

    findings = mod.analyze_python_file(
        path,
        max_function_lines=4,
        max_parameters=3,
    )

    assert [finding.rule for finding in findings] == [
        "function-lines",
        "parameters",
    ]
    assert {finding.symbol for finding in findings} == {"too_large"}
    assert all(finding.path == path for finding in findings)


def test_analyze_python_file_ignores_self_and_cls_parameters(tmp_path: Path) -> None:
    path = tmp_path / "module.py"
    path.write_text(
        "\n".join(
            [
                "class Builder:",
                "    def build(self, a, b, c):",
                "        return a + b + c",
                "    @classmethod",
                "    def make(cls, a, b, c):",
                "        return cls()",
            ]
        ),
        encoding="utf-8",
    )

    findings = mod.analyze_python_file(
        path,
        max_function_lines=10,
        max_parameters=3,
    )

    assert findings == []


def test_collect_violations_skips_tests_and_configured_exceptions(
    tmp_path: Path,
) -> None:
    production = tmp_path / "src" / "large.py"
    production.parent.mkdir()
    production.write_text(
        "def legacy(a, b, c, d):\n    return a + b + c + d\n",
        encoding="utf-8",
    )
    test_file = tmp_path / "tests" / "test_large.py"
    test_file.parent.mkdir()
    test_file.write_text(
        "def helper(a, b, c, d):\n    return a + b + c + d\n",
        encoding="utf-8",
    )
    config = {
        "max_function_lines": 10,
        "max_parameters": 3,
        "exceptions": [
            {
                "path": "src/large.py",
                "symbol": "legacy",
                "rule": "parameters",
                "owner": "@core",
                "reason": "legacy API tracked in issue #7131",
            }
        ],
    }

    violations = mod.collect_violations(
        repo_root=tmp_path,
        paths=[production, test_file],
        config=config,
    )

    assert violations == []


def test_collect_violations_reports_invalid_exception_metadata(tmp_path: Path) -> None:
    config = {
        "max_function_lines": 10,
        "max_parameters": 3,
        "exceptions": [
            {
                "path": "src/large.py",
                "symbol": "legacy",
                "rule": "parameters",
                "owner": "",
                "reason": "temporary",
            }
        ],
    }

    violations = mod.collect_violations(
        repo_root=tmp_path,
        paths=[],
        config=config,
    )

    assert violations == [
        "Invalid exception entry: {'path': 'src/large.py', 'symbol': 'legacy', "
        "'rule': 'parameters', 'owner': '', 'reason': 'temporary'}"
    ]


@pytest.mark.unit
def test_checked_in_architecture_budget_exceptions_are_valid() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    config = mod._load_config(
        repo_root, Path("scripts/config/architecture_budget.json")
    )

    _, invalid = mod._collect_active_exceptions(config)

    assert invalid == []


def test_main_fails_when_changed_production_file_exceeds_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "scripts" / "config" / "architecture_budget.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        json.dumps(
            {
                "max_function_lines": 10,
                "max_parameters": 3,
                "exceptions": [],
            }
        ),
        encoding="utf-8",
    )
    production = tmp_path / "src" / "bad.py"
    production.parent.mkdir()
    production.write_text(
        "def too_many(a, b, c, d):\n    return a + b + c + d\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(mod, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(mod, "_changed_python_files", lambda repo, base: [production])

    assert mod.main(["--config-path", "scripts/config/architecture_budget.json"]) == 1


@pytest.mark.unit
def test_architecture_budget_full_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-scan mode (--all) scans all tracked production files against baseline (UD-25)."""
    config_path = tmp_path / "scripts" / "config" / "architecture_budget.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        json.dumps(
            {
                "max_function_lines": 10,
                "max_parameters": 3,
                "exceptions": [],
            }
        ),
        encoding="utf-8",
    )
    baseline_path = (
        tmp_path / "scripts" / "config" / "architecture_budget_baseline.json"
    )
    baseline_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "description": "test baseline",
                "entries": [
                    {
                        "path": "src/legacy.py",
                        "symbol": "grandfathered",
                        "rule": "function-lines",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    legacy = tmp_path / "src" / "legacy.py"
    legacy.parent.mkdir()
    legacy.write_text(
        "def grandfathered(a, b):\n"
        + "".join(f"    x_{i} = {i}\n" for i in range(15))
        + "    return a + b\n",
        encoding="utf-8",
    )
    clean_changed = tmp_path / "src" / "clean.py"
    clean_changed.write_text("def ok():\n    return 1\n", encoding="utf-8")

    monkeypatch.setattr(mod, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        mod, "_changed_python_files", lambda repo, base: [clean_changed]
    )
    monkeypatch.setattr(
        mod, "_tracked_python_files", lambda repo: [legacy, clean_changed]
    )

    # Changed-only mode ignores unchanged legacy.py
    assert mod.main(["--config-path", "scripts/config/architecture_budget.json"]) == 0

    # Full-scan mode scans legacy.py; with baseline it passes
    assert (
        mod.main(
            [
                "--config-path",
                "scripts/config/architecture_budget.json",
                "--all",
                "--baseline-path",
                "scripts/config/architecture_budget_baseline.json",
            ]
        )
        == 0
    )


@pytest.mark.unit
def test_architecture_budget_full_scan_fails_on_new_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-scan mode fails if any violation is not in the baseline (UD-25 DbC postcondition)."""
    config_path = tmp_path / "scripts" / "config" / "architecture_budget.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        json.dumps(
            {
                "max_function_lines": 10,
                "max_parameters": 3,
                "exceptions": [],
            }
        ),
        encoding="utf-8",
    )
    baseline_path = (
        tmp_path / "scripts" / "config" / "architecture_budget_baseline.json"
    )
    baseline_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "description": "test baseline",
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    production = tmp_path / "src" / "new_bad.py"
    production.parent.mkdir()
    production.write_text(
        "def new_violation(a, b, c, d):\n    return a + b + c + d\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(mod, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(mod, "_tracked_python_files", lambda repo: [production])

    assert (
        mod.main(
            [
                "--config-path",
                "scripts/config/architecture_budget.json",
                "--all",
                "--baseline-path",
                "scripts/config/architecture_budget_baseline.json",
            ]
        )
        == 1
    )


@pytest.mark.unit
def test_checked_in_architecture_budget_baseline_matches_repository() -> None:
    """Repository-wide architecture budget baseline exists and covers all current findings."""
    repo_root = Path(__file__).resolve().parents[3]
    baseline_path = (
        repo_root / "scripts" / "config" / "architecture_budget_baseline.json"
    )
    assert baseline_path.is_file(), f"Checked-in baseline missing: {baseline_path}"

    config = mod._load_config(
        repo_root, Path("scripts/config/architecture_budget.json")
    )
    baseline_entries = mod._load_baseline(
        repo_root, Path("scripts/config/architecture_budget_baseline.json")
    )

    paths = mod._tracked_python_files(repo_root)
    violations = mod.collect_violations(
        repo_root=repo_root,
        paths=paths,
        config=config,
        baseline=baseline_entries,
    )
    assert violations == [], (
        f"Unexpected architecture violations outside baseline: {violations}"
    )


@pytest.mark.unit
def test_resolve_reference_date_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Hierarchy: as_of > SOURCE_DATE_EPOCH > git commit date > UTC fallback."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1762740000")
    assert mod.resolve_reference_date(as_of="2026-11-05") == date(2026, 11, 5)
    assert mod.resolve_reference_date(as_of=None) == date(2025, 11, 10)

    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    monkeypatch.setattr(mod, "_run_git", lambda args, repo: "2026-06-15\n")
    assert mod.resolve_reference_date(repo_root=tmp_path, as_of=None) == date(
        2026, 6, 15
    )


@pytest.mark.unit
def test_architecture_deterministic_expiry_and_pre_expiry_report() -> None:
    """Evaluation uses reference_date to determine active vs expired and pre-expiry window."""
    cfg = {
        "max_function_lines": 10,
        "max_parameters": 3,
        "exceptions": [
            {
                "path": "src/soon.py",
                "symbol": "near",
                "rule": "function-lines",
                "owner": "@t",
                "reason": "issue #1",
                "expires_on": "2026-11-25",
            },
            {
                "path": "src/later.py",
                "symbol": "far",
                "rule": "parameters",
                "owner": "@t",
                "reason": "issue #2",
                "expires_on": "2026-12-31",
            },
        ],
    }
    active, invalid = mod._collect_active_exceptions(
        cfg, reference_date=date(2026, 11, 20)
    )
    assert ("src/soon.py", "near", "function-lines") in active and invalid == []

    active, invalid = mod._collect_active_exceptions(
        cfg, reference_date=date(2026, 11, 30)
    )
    assert active == {("src/later.py", "far", "parameters")} and any(
        "Expired exception" in msg for msg in invalid
    )

    expiring = mod.collect_expiring_exceptions(
        cfg, reference_date=date(2026, 11, 10), within_days=21
    )
    assert (
        len(expiring) == 1
        and expiring[0].path == "src/soon.py"
        and expiring[0].days_remaining == 15
        and "expires in 15d on 2026-11-25" in expiring[0].format()
    )


@pytest.mark.unit
def test_main_with_as_of_and_expiring_within_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """CLI --as-of and --expiring-within-days drive deterministic pre-expiry report."""
    import logging

    cfg_file = tmp_path / "architecture_budget.json"
    cfg_file.write_text(
        json.dumps(
            {
                "max_function_lines": 10,
                "max_parameters": 3,
                "exceptions": [
                    {
                        "path": "src/m.py",
                        "symbol": "f",
                        "rule": "parameters",
                        "owner": "@t",
                        "reason": "issue #1",
                        "expires_on": "2026-11-20",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(mod, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(mod, "_changed_python_files", lambda repo, base: [])

    with caplog.at_level(logging.INFO):
        code = mod.main(
            [
                "--config-path",
                "architecture_budget.json",
                "--as-of",
                "2026-11-10",
                "--expiring-within-days",
                "15",
            ]
        )
    assert code == 0 and "EXPIRING SOON" in caplog.text and "src/m.py:f" in caplog.text


@pytest.mark.unit
def test_checked_in_architecture_budget_exceptions_all_suppress_a_current_violation() -> (
    None
):
    """A stale exception is dead weight and silently re-permits a future regression.

    If the function it names is already back within budget, the exception is no
    longer doing anything - and it would hide the next overshoot without review.
    Tracked by issue #16441 alongside expiry renewal.
    """
    repo_root = Path(__file__).resolve().parents[3]
    config = mod._load_config(
        repo_root, Path("scripts/config/architecture_budget.json")
    )
    active, _invalid = mod._collect_active_exceptions(config)
    max_function_lines = int(config.get("max_function_lines", 100))
    max_parameters = int(config.get("max_parameters", 8))

    findings: set[tuple[str, str, str]] = set()
    for path in mod._tracked_python_files(repo_root):
        if not mod._is_production_python(path, repo_root):
            continue
        rel = path.relative_to(repo_root).as_posix()
        for finding in mod.analyze_python_file(
            path,
            max_function_lines=max_function_lines,
            max_parameters=max_parameters,
        ):
            findings.add((rel, finding.symbol, finding.rule))

    assert sorted(active - findings) == []
