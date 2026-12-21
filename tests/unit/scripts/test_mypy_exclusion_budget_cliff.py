"""Guards for the 2027-01-01 MyPy exclusion budget cliff (#16986).

The schedule cap drops from 36 to 21 on 2027-01-01, so the configured list must
shrink to what mypy still reports (never by trimming live debt), every survivor
must be re-attested past the cliff, and the caps themselves must not drift.

Checks use :func:`_require` rather than a bare ``assert`` so they keep failing
under ``python -O`` (which strips ``assert`` statements).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from scripts import check_mypy_exclusion_budget as checker

REPO_ROOT = Path(__file__).resolve().parents[3]
BUDGET_PATH = REPO_ROOT / "scripts" / "config" / "mypy_exclusion_budget.json"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

CLIFF = date(2027, 1, 1)
RENEWED_THROUGH = date(2027, 3, 31)
PINNED_SCHEDULE = [
    (date(2026, 1, 1), 47),
    (date(2026, 8, 1), 45),
    (date(2026, 10, 1), 36),
    (date(2027, 1, 1), 21),
    (date(2027, 4, 1), 11),
    (date(2027, 7, 1), 0),
]
# mypy aborts discovery for this one before it can report a normal error.
INVALID_PACKAGE_MARKER = "is not a valid Python package name"
ERROR_LINE = re.compile(r"^(?P<path>[^:]+):\d+(?::\d+)?: error:")
MYPY_AUDIT_TIMEOUT_SECONDS = 900


def _require(condition: bool, message: str) -> None:
    """Fail with ``message`` unless ``condition`` holds (survives ``python -O``)."""
    if not condition:
        raise AssertionError(message)


def _real_budget() -> tuple[list[checker.BudgetEntry], list[checker.ScheduleEntry]]:
    return checker.load_budget(BUDGET_PATH)


def _run_checker(today: date) -> int:
    return checker.main(
        [
            "--pyproject",
            str(PYPROJECT_PATH),
            "--budget",
            str(BUDGET_PATH),
            "--today",
            today.isoformat(),
            "--repo-root",
            str(REPO_ROOT),
        ]
    )


@pytest.mark.unit
def test_configured_count_fits_cap_after_cliff() -> None:
    """(a) The configured list must not exceed the cap that starts 2027-01-01."""
    entries, schedule = _real_budget()
    cap = checker.active_cap(schedule, CLIFF)

    _require(
        len(entries) <= cap,
        f"{len(entries)} exclusions configured, cap on {CLIFF} is {cap}",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "today",
    [CLIFF, date(2027, 1, 2), RENEWED_THROUGH],
    ids=["cliff-day", "day-after-cliff", "renewal-boundary"],
)
def test_real_budget_passes_across_cliff_boundaries(
    today: date, capsys: pytest.CaptureFixture[str]
) -> None:
    """(c) The real budget is clean on every day through the renewal date."""
    status = _run_checker(today)
    stderr = capsys.readouterr().err

    _require(status == 0, f"budget check failed on {today}:\n{stderr}")


@pytest.mark.unit
def test_every_exclusion_is_renewed_past_the_cliff() -> None:
    """(c) No survivor may expire before the renewal boundary."""
    entries, _ = _real_budget()
    lapsing = [e.path for e in entries if e.expires_on < RENEWED_THROUGH]

    _require(not lapsing, f"expire before {RENEWED_THROUGH}: {lapsing}")


@pytest.mark.unit
def test_real_coverage_gates_reattested_past_jan_2027() -> None:
    """(d) AC-8: all six gates carry a ratchet_on date past the cliff."""
    gates = {gate.name: gate for gate in checker.load_coverage_gates(BUDGET_PATH)}

    _require(
        set(gates) >= checker.REQUIRED_COVERAGE_GATES,
        "a required coverage gate is missing",
    )
    stale = {
        name: gate.ratchet_on.isoformat()
        for name, gate in gates.items()
        if name in checker.REQUIRED_COVERAGE_GATES and gate.ratchet_on < RENEWED_THROUGH
    }
    _require(not stale, f"ratchet_on before {RENEWED_THROUGH}: {stale}")


@pytest.mark.unit
def test_schedule_caps_are_pinned_exactly() -> None:
    """(e) A future edit cannot silently widen (or tighten) a ratchet cap."""
    _, schedule = _real_budget()
    actual = [(entry.effective_on, entry.max_exclusions) for entry in schedule]

    _require(actual == PINNED_SCHEDULE, f"schedule drifted: {actual}")


def _tracked_python_files(target: str) -> list[Path]:
    root = REPO_ROOT / target
    if root.is_file():
        return [root]
    return [p for p in root.rglob("*") if p.suffix in {".py", ".pyi"}]


def _audit_config(tmp_path: Path) -> Path:
    """Copy pyproject with ``[tool.mypy].exclude`` emptied so mypy sees it all."""
    text = PYPROJECT_PATH.read_text(encoding="utf-8")
    head, marker, tail = text.partition("[tool.mypy]\n")
    emptied = re.sub(
        r"^exclude = \[.*?^\]\n",
        "exclude = []\n",
        tail,
        count=1,
        flags=re.DOTALL | re.MULTILINE,
    )
    config = tmp_path / "audit_pyproject.toml"
    config.write_text(head + marker + emptied, encoding="utf-8")
    parsed = checker.tomllib.loads(config.read_text(encoding="utf-8"))
    _require(parsed["tool"]["mypy"]["exclude"] == [], "audit config kept excludes")
    return config


def _mypy_output(targets: list[str], config: Path) -> str:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            *targets,
            "--config-file",
            str(config),
            "--no-error-summary",
            "--no-pretty",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=MYPY_AUDIT_TIMEOUT_SECONDS,
    )
    return result.stdout + result.stderr


def _error_paths(output: str) -> list[str]:
    matches = (ERROR_LINE.match(line) for line in output.splitlines())
    return [m.group("path") for m in matches if m is not None]


def _is_under(path: str, exclusion: str) -> bool:
    prefix = exclusion if exclusion.endswith("/") else f"{exclusion}/"
    return path == exclusion or path.startswith(prefix)


def _outermost(paths: list[str]) -> list[str]:
    """Drop paths nested in another path; mypy rejects overlapping targets."""
    return [p for p in paths if not any(o != p and _is_under(p, o) for o in paths)]


@pytest.mark.slow
@pytest.mark.timeout(MYPY_AUDIT_TIMEOUT_SECONDS)
def test_every_configured_exclusion_is_still_reported_by_mypy(
    tmp_path: Path,
) -> None:
    """(b) Live-debt guard: an exclusion mypy no longer reports must be deleted.

    Run explicitly with ``-m slow`` under the CI pins (mypy 1.20.1, numpy 2.2.6).
    A path with no Python files, or with no error once un-excluded, is stale.
    """
    pytest.importorskip("mypy")
    entries, _ = _real_budget()
    config = _audit_config(tmp_path)
    configured = [entry.path for entry in entries]
    scannable = [p for p in configured if _tracked_python_files(p)]
    package_blocked = [p for p in scannable if p.endswith("2D_Golf_Model")]
    audited = _outermost([p for p in scannable if p not in package_blocked])

    error_paths = _error_paths(_mypy_output(audited, config)) if audited else []
    reported = {p for p in scannable if any(_is_under(e, p) for e in error_paths)}
    for path in package_blocked:
        if INVALID_PACKAGE_MARKER in _mypy_output([path], config):
            reported.add(path)

    stale = [p for p in configured if p not in reported]
    _require(not stale, f"{len(stale)} exclusions mypy no longer reports: {stale}")


@pytest.mark.unit
def test_pyproject_and_budget_agree_on_exclusion_paths() -> None:
    """The deletion must land in pyproject.toml and the budget file together."""
    entries, _ = _real_budget()
    budget_paths = sorted(entry.path for entry in entries)
    pyproject_paths = sorted(checker.load_pyproject_exclusions(PYPROJECT_PATH))

    _require(budget_paths == pyproject_paths, "pyproject/budget path sets differ")
    _require(
        json.loads(BUDGET_PATH.read_text(encoding="utf-8"))["schema_version"] == 1,
        "unexpected budget schema_version",
    )
