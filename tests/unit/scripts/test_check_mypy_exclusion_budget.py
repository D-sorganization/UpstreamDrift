from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
import yaml
from scripts import check_mypy_exclusion_budget as checker

# The autouse ``_prevent_repo_root_io`` fixture chdirs every test into
# ``tmp_path`` (#7935), so repository files must be addressed absolutely.
REPO_ROOT = Path(__file__).resolve().parents[3]
BUDGET_PATH = REPO_ROOT / "scripts" / "config" / "mypy_exclusion_budget.json"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _pyproject(tmp_path: Path, exclusions: list[str]) -> Path:
    quoted_exclusions = ",\n".join(f'    "{entry}"' for entry in exclusions)
    return _write(
        tmp_path / "pyproject.toml",
        f'[tool.mypy]\npython_version = "3.10"\nexclude = [\n{quoted_exclusions}\n]\n',
    )


def _pyproject_with_override(
    tmp_path: Path, exclusions: list[str], override: str
) -> Path:
    pyproject = _pyproject(tmp_path, exclusions)
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8") + "\n" + override,
        encoding="utf-8",
    )
    return pyproject


def _budget(tmp_path: Path, entries: list[dict[str, str]], cap: int = 5) -> Path:
    lines = [
        "{",
        '  "schema_version": 1,',
        '  "schedule": [{"effective_on": "2026-01-01", "max_exclusions": '
        f"{cap}" + "}],",
        '  "coverage_gates": [',
        '    {"name": "api-routes", "path": "src/api/routes/", '
        '"min_coverage": 30.0, "owner": "@api", '
        '"reason": "API route coverage ratchet", "ratchet_to": 35.0, '
        '"ratchet_on": "2026-08-01"},',
        '    {"name": "data-io", "path": "src/shared/python/data_io/", '
        '"min_coverage": 30.0, "owner": "@motion-analysis", '
        '"reason": "data import/export coverage ratchet", "ratchet_to": 35.0, '
        '"ratchet_on": "2026-08-01"},',
        '    {"name": "execution-checkpointing", '
        '"path": "src/shared/python/engine_core/", "min_coverage": 30.0, '
        '"owner": "@engine-core", '
        '"reason": "execution checkpoint coverage ratchet", '
        '"ratchet_to": 35.0, "ratchet_on": "2026-08-01"},',
        '    {"name": "deployment", "path": "src/deployment/", '
        '"min_coverage": 30.0, "owner": "@deployment", '
        '"reason": "deployment coverage ratchet", "ratchet_to": 35.0, '
        '"ratchet_on": "2026-08-01"},',
        '    {"name": "optimization", "path": "src/shared/python/optimization/", '
        '"min_coverage": 30.0, "owner": "@physics-core", '
        '"reason": "optimization coverage ratchet", "ratchet_to": 35.0, '
        '"ratchet_on": "2026-08-01"},',
        '    {"name": "engine-adapters", "path": "src/engines/", '
        '"min_coverage": 30.0, "owner": "@engine-integrations", '
        '"reason": "engine adapter coverage ratchet", "ratchet_to": 35.0, '
        '"ratchet_on": "2026-08-01"}',
        "  ],",
        '  "exclusions": [',
    ]
    rendered_entries = []
    for entry in entries:
        rendered_entries.append(
            "    {"
            f'"path": "{entry.get("path", "")}", '
            f'"owner": "{entry.get("owner", "")}", '
            f'"reason": "{entry.get("reason", "")}", '
            f'"expires_on": "{entry.get("expires_on", "")}"'
            "}"
        )
    lines.append(",\n".join(rendered_entries))
    lines.extend(["  ]", "}", ""])
    return _write(tmp_path / "scripts" / "config" / "budget.json", "\n".join(lines))


@pytest.mark.unit
def test_budget_passes_when_pyproject_matches_metadata_and_cap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A matching, owned, unexpired budget should pass the ratchet."""
    exclusions = ["src/legacy/", "src/typed_later.py"]
    pyproject = _pyproject(tmp_path, exclusions)
    budget = _budget(
        tmp_path,
        [
            {
                "path": "src/legacy/",
                "owner": "@platform",
                "reason": "legacy imports need incremental typing",
                "expires_on": "2026-08-01",
            },
            {
                "path": "src/typed_later.py",
                "owner": "@physics-core",
                "reason": "third-party stubs diverge across supported runners",
                "expires_on": "2026-08-01",
            },
        ],
        cap=2,
    )

    assert (
        checker.main(
            [
                "--pyproject",
                str(pyproject),
                "--budget",
                str(budget),
                "--today",
                "2026-05-03",
            ]
        )
        == 0
    )
    assert "mypy exclusion budget passed" in capsys.readouterr().out


@pytest.mark.unit
def test_budget_fails_for_missing_owner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every exclusion needs an accountable owner."""
    pyproject = _pyproject(tmp_path, ["src/legacy/"])
    budget = _budget(
        tmp_path,
        [
            {
                "path": "src/legacy/",
                "owner": "",
                "reason": "legacy imports need incremental typing",
                "expires_on": "2026-08-01",
            }
        ],
    )

    assert (
        checker.main(
            [
                "--pyproject",
                str(pyproject),
                "--budget",
                str(budget),
                "--today",
                "2026-05-03",
            ]
        )
        == 1
    )
    assert "missing owner" in capsys.readouterr().err


@pytest.mark.unit
def test_budget_fails_for_expired_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Expired exclusions must be removed or renewed deliberately."""
    pyproject = _pyproject(tmp_path, ["src/legacy/"])
    budget = _budget(
        tmp_path,
        [
            {
                "path": "src/legacy/",
                "owner": "@platform",
                "reason": "legacy imports need incremental typing",
                "expires_on": "2026-05-02",
            }
        ],
    )

    assert (
        checker.main(
            [
                "--pyproject",
                str(pyproject),
                "--budget",
                str(budget),
                "--today",
                "2026-05-03",
            ]
        )
        == 1
    )
    assert "expired on 2026-05-02" in capsys.readouterr().err


@pytest.mark.unit
def test_budget_fails_when_pyproject_adds_unbudgeted_exclusion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The TOML exclude list cannot grow without explicit budget metadata."""
    pyproject = _pyproject(tmp_path, ["src/legacy/", "src/new_skip/"])
    budget = _budget(
        tmp_path,
        [
            {
                "path": "src/legacy/",
                "owner": "@platform",
                "reason": "legacy imports need incremental typing",
                "expires_on": "2026-08-01",
            }
        ],
    )

    assert (
        checker.main(
            [
                "--pyproject",
                str(pyproject),
                "--budget",
                str(budget),
                "--today",
                "2026-05-03",
            ]
        )
        == 1
    )
    assert "not present in budget" in capsys.readouterr().err


@pytest.mark.unit
def test_budget_fails_when_count_exceeds_current_schedule_cap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The active schedule cap is a ratchet and cannot be exceeded."""
    exclusions = ["src/one.py", "src/two.py"]
    pyproject = _pyproject(tmp_path, exclusions)
    budget = _budget(
        tmp_path,
        [
            {
                "path": "src/one.py",
                "owner": "@platform",
                "reason": "legacy imports need incremental typing",
                "expires_on": "2026-08-01",
            },
            {
                "path": "src/two.py",
                "owner": "@platform",
                "reason": "legacy imports need incremental typing",
                "expires_on": "2026-08-01",
            },
        ],
        cap=1,
    )

    assert (
        checker.main(
            [
                "--pyproject",
                str(pyproject),
                "--budget",
                str(budget),
                "--today",
                "2026-05-03",
            ]
        )
        == 1
    )
    assert "exclusions exceed active cap" in capsys.readouterr().err


@pytest.mark.unit
def test_budget_fails_when_schedule_cap_increases() -> None:
    """Ratchet schedules can hold steady or shrink, but cannot loosen."""
    errors = checker.validate_budget(
        pyproject_exclusions=["src/legacy/"],
        budget_entries=[
            checker.BudgetEntry(
                path="src/legacy/",
                owner="@platform",
                reason="legacy imports need incremental typing",
                expires_on=date(2026, 8, 1),
            )
        ],
        schedule=[
            checker.ScheduleEntry(
                effective_on=date(2026, 1, 1),
                max_exclusions=1,
            ),
            checker.ScheduleEntry(
                effective_on=date(2026, 8, 1),
                max_exclusions=2,
            ),
        ],
        today=date(2026, 5, 3),
    )

    assert any("max_exclusions increases" in error for error in errors)


@pytest.mark.unit
def test_budget_fails_for_ignore_errors_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whole-module ignore_errors bypasses are not accountable enough."""
    pyproject = _pyproject_with_override(
        tmp_path,
        ["src/legacy/"],
        "\n".join(
            [
                "[[tool.mypy.overrides]]",
                'module = ["src.shared.python.plotting.*"]',
                "ignore_errors = true",
            ]
        ),
    )
    budget = _budget(
        tmp_path,
        [
            {
                "path": "src/legacy/",
                "owner": "@platform",
                "reason": "legacy imports need incremental typing",
                "expires_on": "2026-08-01",
            }
        ],
    )

    assert (
        checker.main(
            [
                "--pyproject",
                str(pyproject),
                "--budget",
                str(budget),
                "--today",
                "2026-05-03",
            ]
        )
        == 1
    )
    assert "ignore_errors=true" in capsys.readouterr().err


@pytest.mark.unit
def test_coverage_gate_validation_requires_production_packages() -> None:
    """Coverage ratchet metadata must include the production-critical packages."""
    errors, _warnings = checker.validate_coverage_gates(
        [
            checker.CoverageGate(
                name="api-routes",
                path="src/api/routes/",
                min_coverage=30.0,
                owner="@api",
                reason="API route coverage ratchet",
                ratchet_to=35.0,
                ratchet_on=date(2026, 8, 1),
            )
        ],
        today=date(2026, 5, 3),
    )

    assert "coverage gate missing required package: deployment" in errors


@pytest.mark.unit
def test_expired_gate_ratchet_warns_but_does_not_fail() -> None:
    """Since #10965 the gates are CI-enforced: expired ratchet_on is non-fatal."""
    gate_paths = {
        "api-routes": "src/api/routes/",
        "data-io": "src/shared/python/data_io/",
        "deployment": "src/deployment/",
        "engine-adapters": "src/engines/",
        "execution-checkpointing": "src/shared/python/engine_core/",
        "optimization": "src/shared/python/optimization/",
    }
    errors, warnings = checker.validate_coverage_gates(
        [
            checker.CoverageGate(
                name=name,
                path=gate_paths[name],
                min_coverage=30.0,
                owner="@owner",
                reason="ratchet",
                ratchet_to=35.0,
                ratchet_on=date(2026, 8, 1),
            )
            for name in sorted(checker.REQUIRED_COVERAGE_GATES)
        ],
        today=date(2026, 9, 1),
    )

    assert errors == []
    assert all("coverage ratchet expired on 2026-08-01" in w for w in warnings)
    assert len(warnings) == len(checker.REQUIRED_COVERAGE_GATES)


@pytest.mark.unit
def test_ci_standard_runs_mypy_exclusion_budget() -> None:
    """The ratchet is only useful when the main CI gate runs it."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci-standard.yml").read_text(
            encoding="utf-8"
        )
    )
    code_quality_steps = workflow["jobs"]["code-quality"]["steps"]
    quality_gate_needs = workflow["jobs"]["quality-gate"]["needs"]

    assert "code-quality" in quality_gate_needs

    matching_steps = [
        step
        for step in code_quality_steps
        if step.get("name") == "MyPy Exclusion Budget"
    ]

    assert matching_steps == [
        {
            "name": "MyPy Exclusion Budget",
            "run": "python3 scripts/check_mypy_exclusion_budget.py",
        }
    ]


@pytest.mark.unit
def test_real_budget_has_next_reduction_before_current_expiry() -> None:
    """The type-debt ratchet needs a concrete near-term shrink milestone."""
    budget_entries, schedule = checker.load_budget(BUDGET_PATH)
    today = date(2026, 5, 3)
    current_cap = checker.active_cap(schedule, today)
    earliest_expiry = min(entry.expires_on for entry in budget_entries)

    future_reductions = [
        entry
        for entry in schedule
        if entry.effective_on > today and entry.max_exclusions < current_cap
    ]

    assert future_reductions
    assert min(entry.effective_on for entry in future_reductions) <= earliest_expiry


@pytest.mark.unit
def test_real_budget_defines_production_coverage_gates() -> None:
    """Production-critical packages need explicit coverage expectations."""
    budget_data = json.loads(BUDGET_PATH.read_text(encoding="utf-8"))
    gates = {gate["name"]: gate for gate in budget_data.get("coverage_gates", [])}
    today = date.today()

    assert set(gates) >= {
        "api-routes",
        "data-io",
        "execution-checkpointing",
        "deployment",
        "optimization",
        "engine-adapters",
    }
    for gate in gates.values():
        # Floors are measurement-backed: they must never exceed the coverage
        # actually measured for the package when set (#10965).
        assert gate["min_coverage"] > 0.0
        if "ratchet_to" in gate:
            assert gate["ratchet_to"] > gate["min_coverage"]
        # Since #10965 every required gate is CI-enforced by
        # check_coverage_gates.py, so ratchet_on must be a future
        # re-attestation date.
        #
        # Known expiry behaviour, recorded in #16990 review and deliberately
        # not worked around here: the comparison is strict, so the six gates
        # renewed to 2027-03-31 by #16986 start failing on that date itself,
        # and the schedule cap drops 21 -> 11 the next day (2027-04-01). The
        # re-attestation therefore has to happen strictly before 2027-03-31
        # with at least seven exclusions deleted from live debt.
        assert date.fromisoformat(gate["ratchet_on"]) > today


@pytest.mark.unit
def test_budget_fails_when_exclusion_matches_no_tracked_files() -> None:
    """Every exclusion must match at least one tracked repository file."""
    errors = checker.validate_budget(
        pyproject_exclusions=["src/legacy/", "src/ghost.py"],
        budget_entries=[
            checker.BudgetEntry(
                path="src/legacy/",
                owner="@platform",
                reason="legacy imports need incremental typing",
                expires_on=date(2026, 8, 1),
            ),
            checker.BudgetEntry(
                path="src/ghost.py",
                owner="@platform",
                reason="nonexistent file exclusion",
                expires_on=date(2026, 8, 1),
            ),
        ],
        schedule=[
            checker.ScheduleEntry(
                effective_on=date(2026, 1, 1),
                max_exclusions=5,
            )
        ],
        today=date(2026, 5, 3),
        tracked_files={"src/legacy/mod.py"},
    )

    assert "src/ghost.py: exclusion matches no tracked files" in errors


@pytest.mark.unit
def test_main_fails_when_exclusion_matches_no_tracked_files_in_git(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The checker CLI rejects exclusions matching no files in a git repo."""
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    legacy_file = tmp_path / "src" / "legacy" / "mod.py"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_file.write_text("# tracked\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "src/legacy/mod.py"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )

    pyproject = _pyproject(tmp_path, ["src/legacy/", "src/ghost.py"])
    budget = _budget(
        tmp_path,
        [
            {
                "path": "src/legacy/",
                "owner": "@platform",
                "reason": "legacy imports need incremental typing",
                "expires_on": "2026-08-01",
            },
            {
                "path": "src/ghost.py",
                "owner": "@platform",
                "reason": "ghost file",
                "expires_on": "2026-08-01",
            },
        ],
    )

    assert (
        checker.main(
            [
                "--pyproject",
                str(pyproject),
                "--budget",
                str(budget),
                "--today",
                "2026-05-03",
                "--repo-root",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert "src/ghost.py: exclusion matches no tracked files" in capsys.readouterr().err


@pytest.mark.unit
def test_real_budget_passes_at_october_ratchet() -> None:
    """The real repository budget must pass cleanly at the 2026-10-01 ratchet."""
    assert (
        checker.main(
            [
                "--pyproject",
                str(REPO_ROOT / "pyproject.toml"),
                "--budget",
                str(BUDGET_PATH),
                "--today",
                "2026-10-01",
                "--repo-root",
                str(REPO_ROOT),
            ]
        )
        == 0
    )
