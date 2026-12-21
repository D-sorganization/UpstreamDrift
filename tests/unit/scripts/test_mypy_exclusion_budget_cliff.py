"""Guards for the 2027-01-01 MyPy exclusion budget cliff (#16986).

The schedule cap drops from 36 to 21 on 2027-01-01, so the configured list must
shrink to what mypy still reports (never by trimming live debt), every survivor
must be re-attested past the cliff, and the caps themselves must not drift.

Every exclusion deleted by that batch also needs a recorded disposition in
:data:`REMOVED_EXCLUSIONS` — either mypy actually scanned it under the standard
invocation, or it can never reach it — so the audit cannot pass on a path nobody
looked at. :func:`_live_debt_problems` classifies each mypy run and fails closed
when an audit did not happen.

Checks use :func:`_require` rather than a bare ``assert`` so they keep failing
under ``python -O`` (which strips ``assert`` statements).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest
import yaml
from scripts import check_mypy_exclusion_budget as checker

REPO_ROOT = Path(__file__).resolve().parents[3]
BUDGET_PATH = REPO_ROOT / "scripts" / "config" / "mypy_exclusion_budget.json"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
CI_STANDARD_PATH = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"
BASELINE_SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "run_full_mypy_baseline.py"
FETCH_TOOLS_ACTION_PATH = (
    REPO_ROOT / ".github" / "actions" / "fetch-pinned-tools" / "action.yml"
)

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
    """Copy pyproject with ``[tool.mypy].exclude`` emptied so mypy sees it all.

    ``mypy_path`` is made absolute because mypy resolves it relative to the
    config file: a copy in ``tmp_path`` would otherwise audit without the
    repository's own stubs, measuring a different tree than the CI gate does.
    """
    text = PYPROJECT_PATH.read_text(encoding="utf-8")
    head, marker, tail = text.partition("[tool.mypy]\n")
    emptied = re.sub(
        r"^exclude = \[.*?^\]\n",
        "exclude = []\n",
        tail,
        count=1,
        flags=re.DOTALL | re.MULTILINE,
    )
    anchored = re.sub(
        r'^mypy_path = "(?![/A-Z]:)([^"]+)"$',
        lambda match: f'mypy_path = "{(REPO_ROOT / match.group(1)).as_posix()}"',
        emptied,
        count=1,
        flags=re.MULTILINE,
    )
    config = tmp_path / "audit_pyproject.toml"
    config.write_text(head + marker + anchored, encoding="utf-8")
    parsed = checker.tomllib.loads(config.read_text(encoding="utf-8"))
    section = parsed["tool"]["mypy"]
    _require(section["exclude"] == [], "audit config kept excludes")
    _require(
        _search_paths_are_checkout_local(section),
        f"audit config lost the repository stubs: {section.get('mypy_path')!r}",
    )
    return config


def _search_paths_are_checkout_local(section: dict[str, object]) -> bool:
    """Return True when every mypy search path is an existing absolute directory."""
    raw = section.get("mypy_path", "")
    entries = raw if isinstance(raw, list) else [str(raw)]
    paths = [Path(str(entry).strip()) for entry in entries if str(entry).strip()]

    return bool(paths) and all(path.is_absolute() and path.is_dir() for path in paths)


# ---------------------------------------------------------------------------
# Removal audit ledger
# ---------------------------------------------------------------------------

#: Every root the standard mypy invocation is pointed at: the CI baseline gate
#: (``scripts/ci/run_full_mypy_baseline.py``) and the changed-file lane scan
#: ``src``, and the #16986 measurement additionally scanned ``installer``.
STANDARD_MYPY_TARGETS: tuple[str, ...] = ("src", "installer")

#: Paths whose name mypy refuses to discover, so they can never be passed as a
#: target. The guard probes each one and fails if it stops being blocked,
#: because then the audit silently skipped a path mypy does scan.
PACKAGE_BLOCKED: tuple[str, ...] = (
    "src/engines/Simscape_Multibody_Models/2D_Golf_Model",
)


AUDITED = "audited"
OUT_OF_SCOPE = "out_of_scope"
VALID_DISPOSITIONS = (AUDITED, OUT_OF_SCOPE)

#: Exclusions configured at the pre-cliff baseline (17 deleted + 18 renewed).
#: Pinned so removing an exclusion without recording a disposition below fails
#: instead of passing on silence.
PRE_CLIFF_EXCLUSION_COUNT = 35


@dataclass(frozen=True)
class RemovalAudit:
    """Recorded disposition of one exclusion removed by #16986."""

    path: str
    disposition: str
    evidence: str


_SRC_AUDIT_EVIDENCE = (
    "un-excluded in the src+installer audit run and attributed zero errors "
    "(665-error attribution, mypy 1.20.1 / numpy 2.2.6); re-checked live by "
    "test_mypy_audit_is_complete_for_survivors_and_removals"
)

REMOVED_EXCLUSIONS: tuple[RemovalAudit, ...] = (
    RemovalAudit(
        "vendor/",
        OUT_OF_SCOPE,
        "not reachable by the standard invocation: it is neither a target root "
        "nor under one, and it is absent from [tool.mypy].mypy_path, so mypy "
        "never discovers or follows a vendor file. vendor/ud-tools *is* "
        "materialised in CI by .github/actions/fetch-pinned-tools before the "
        "mypy steps, so the empty submodule seen in a local checkout is not "
        "the evidence for this removal (#16990 review).",
    ),
    RemovalAudit("installer/", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit("src/api/routes/analysis_tools.py", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit("src/api/routes/physics.py", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit("src/api/routes/putting_green.py", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit("src/deployment/realtime/controller.py", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit(
        "src/engines/physics_engines/drake/python/src/pose_editor_tab.py",
        AUDITED,
        _SRC_AUDIT_EVIDENCE,
    ),
    RemovalAudit(
        "src/engines/physics_engines/drake/python/tests/", AUDITED, _SRC_AUDIT_EVIDENCE
    ),
    RemovalAudit(
        "src/engines/physics_engines/mujoco/docker/", AUDITED, _SRC_AUDIT_EVIDENCE
    ),
    RemovalAudit("src/learning/imitation/dataset.py", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit("src/shared/models/", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit("src/shared/python/ai/gui/", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit(
        "src/shared/python/model_generation/core/constants.py",
        AUDITED,
        _SRC_AUDIT_EVIDENCE,
    ),
    RemovalAudit(
        "src/shared/python/model_generation/core/physics_validation.py",
        AUDITED,
        _SRC_AUDIT_EVIDENCE,
    ),
    RemovalAudit(
        "src/shared/python/perturbation/statistics.py", AUDITED, _SRC_AUDIT_EVIDENCE
    ),
    RemovalAudit("src/shared/python/pose_editor/", AUDITED, _SRC_AUDIT_EVIDENCE),
    RemovalAudit("src/shared/python/ui/adapters/", AUDITED, _SRC_AUDIT_EVIDENCE),
)


@dataclass(frozen=True)
class MypyRun:
    """One mypy invocation; ``returncode`` None means it never reached a verdict."""

    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    detail: str = ""

    def combined(self) -> str:
        return f"{self.stdout}{self.stderr}"


#: mypy exits 0 with nothing to report and 1 with diagnostics; every other
#: status (usage error, fatal error, interrupt) means the sources were never
#: analysed, so treating it as "not reported" would be reading silence as clean.
MYPY_CLEAN = 0
MYPY_REPORTED = 1
AUDIT_STATUSES = (MYPY_CLEAN, MYPY_REPORTED)


def _invoke_mypy(targets: Sequence[str], config: Path) -> MypyRun:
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
    return MypyRun(result.returncode, result.stdout, result.stderr)


def _run_mypy(targets: Sequence[str], config: Path) -> MypyRun:
    """Run mypy, turning "never ran" into a status-less :class:`MypyRun`."""
    try:
        return _invoke_mypy(targets, config)
    except subprocess.TimeoutExpired:
        return MypyRun(None, detail=f"timed out after {MYPY_AUDIT_TIMEOUT_SECONDS}s")
    except OSError as exc:
        return MypyRun(None, detail=f"could not start mypy: {exc}")


def _audit_problem(run: MypyRun, what: str) -> str | None:
    """Return why ``run`` proves nothing about ``what``, or None when it is an audit."""
    if run.returncode is None:
        return f"the mypy audit of {what} did not run: {run.detail or 'no exit status'}"
    if run.returncode not in AUDIT_STATUSES:
        tail = (run.detail or run.combined()).strip()[-300:] or "no output"
        return (
            f"the mypy audit of {what} did not run: exit status {run.returncode} "
            f"is neither clean nor reported ({tail})"
        )
    return None


def _live_debt_problems(
    survivors: Sequence[str],
    removals: Sequence[RemovalAudit],
    config: Path,
    run: Callable[[Sequence[str], Path], MypyRun],
    package_blocked: Sequence[str] = PACKAGE_BLOCKED,
) -> list[str]:
    """Return every problem found by un-excluding the budget paths with ``run``.

    An empty list is only returned when each path in scope was demonstrably
    scanned and got a verdict: survivors must still be reported by mypy, and
    removals recorded ``audited`` must not be. A run whose status is outside the
    audit vocabulary, a target set that never covered a path, and an invalid
    package outside :data:`PACKAGE_BLOCKED` are all problems rather than silence.
    """
    problems: list[str] = []
    audited_removals: list[str] = []
    for audit in removals:
        if audit.disposition == AUDITED:
            audited_removals.append(audit.path)
        elif audit.disposition != OUT_OF_SCOPE:
            problems.append(
                f"{audit.path}: unknown removal disposition {audit.disposition!r}"
            )

    expected = list(dict.fromkeys([*survivors, *audited_removals]))
    double_booked = sorted(set(survivors) & set(audited_removals))
    if double_booked:
        problems.append(
            f"paths booked as both a survivor and a removal: {double_booked}"
        )

    scannable: list[str] = []
    for path in expected:
        if _tracked_python_files(path):
            scannable.append(path)
        else:
            problems.append(
                f"audit incomplete: {path} has no Python files in this checkout, "
                "so nothing was measured there"
            )

    blocked = list(package_blocked)
    for path in blocked:
        probe = run([path], config)
        if INVALID_PACKAGE_MARKER in probe.combined():
            continue
        probe_problem = _audit_problem(probe, path)
        if probe_problem is not None:
            problems.append(f"{probe_problem} while probing the package blocker")
        else:
            problems.append(
                f"{path}: recorded as package-blocked but mypy audits it "
                f"(exit status {probe.returncode}); the audit would skip a live path"
            )

    targets = _outermost([path for path in scannable if path not in blocked])
    if not targets:
        problems.append("audit incomplete: no auditable targets were left to scan")
        return problems

    combined_run = run(targets, config)
    status_problem = _audit_problem(combined_run, ", ".join(targets))
    if status_problem is not None:
        problems.append(status_problem)
        return problems

    output = combined_run.combined()
    error_paths = _error_paths(output)
    if INVALID_PACKAGE_MARKER in output:
        problems.append(
            f"audit incomplete: mypy reported '{INVALID_PACKAGE_MARKER}' outside the "
            f"recorded package-blocked set {blocked}, which aborts discovery"
        )
        return problems
    if combined_run.returncode == MYPY_REPORTED and not error_paths:
        problems.append(
            "audit incomplete: mypy exited 1 without a single error line, "
            f"so no path could be attributed ({output.strip()[-300:] or 'no output'})"
        )
        return problems

    reported = {
        path for path in scannable if any(_is_under(e, path) for e in error_paths)
    }
    # A blocked package cannot be proven clean, so its exclusion stays load-bearing.
    reported.update(path for path in blocked if path in expected)

    stale_survivors = [path for path in survivors if path not in reported]
    if stale_survivors:
        problems.append(
            f"{len(stale_survivors)} configured exclusions mypy no longer reports: {stale_survivors}"
        )
    live_removals = [path for path in audited_removals if path in reported]
    if live_removals:
        problems.append(
            f"{len(live_removals)} removed exclusions are still reported by mypy: {live_removals}"
        )
    return problems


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
def test_mypy_audit_is_complete_for_survivors_and_removals(
    tmp_path: Path,
) -> None:
    """(b) Live-debt guard over survivors *and* removals.

    Run explicitly with ``-m slow`` under the CI pins (mypy 1.20.1, numpy 2.2.6).
    A survivor mypy no longer reports must be deleted; a removed path that mypy
    reports must be re-added (which needs cap headroom). An audit that did not
    actually run fails closed instead of reading as clean.
    """
    pytest.importorskip("mypy")
    entries, _ = _real_budget()
    config = _audit_config(tmp_path)

    problems = _live_debt_problems(
        [entry.path for entry in entries], REMOVED_EXCLUSIONS, config, _run_mypy
    )
    _require(not problems, "mypy exclusion audit failed:\n" + "\n".join(problems))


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


# ---------------------------------------------------------------------------
# Fail-closed audit contract (unit; no mypy run needed)
# ---------------------------------------------------------------------------

#: Cheap real paths used as audit fixtures: both exist and hold Python files.
_LIVE_FIXTURE = "src/shared/python/pose_editor/"
_GONE_FIXTURE = "src/shared/python/ui/adapters/"
_ABSENT_FIXTURE = "src/shared/python/no_such_excluded_package/"
_DUMMY_CONFIG = Path("audit_pyproject.toml")


def _stub_runner(
    responses: dict[frozenset[str], MypyRun],
) -> Callable[[Sequence[str], Path], MypyRun]:
    """Return a stand-in ``_run_mypy`` answering by target set."""

    def run(targets: Sequence[str], config: Path) -> MypyRun:
        key = frozenset(targets)
        _require(
            key in responses,
            f"stub mypy got unexpected targets {sorted(key)} with config {config}",
        )
        return responses[key]

    return run


def _error_line(path: str) -> str:
    return f"{path}:3:1: error: Missing type descriptor\n"


@pytest.mark.unit
def test_mypy_status_outside_the_audit_vocabulary_is_not_clean() -> None:
    """A usage, fatal or timed-out run must not be readable as "nothing reported"."""
    for returncode, detail in (
        (2, "mypy: error: unrecognized arguments"),
        (3, "mypy: fatal: INTERNAL ERROR"),
        (None, "timed out"),
    ):
        problem = _audit_problem(
            MypyRun(returncode=returncode, stdout="", stderr=detail), "installer"
        )
        _require(
            problem is not None and "did not run" in problem,
            f"exit status {returncode} was classified as an audit: {problem!r}",
        )


@pytest.mark.unit
def test_mypy_clean_and_reported_statuses_are_real_audits() -> None:
    """Exit 0 (nothing to report) and 1 (errors reported) are both audits."""
    clean = _audit_problem(MypyRun(returncode=0, stdout="", stderr=""), "installer")
    reported = _audit_problem(
        MypyRun(
            returncode=1, stdout=_error_line(_LIVE_FIXTURE + "editor.py"), stderr=""
        ),
        "installer",
    )

    _require(clean is None, f"clean run rejected: {clean}")
    _require(reported is None, f"reported run rejected: {reported}")


@pytest.mark.unit
def test_error_status_without_error_lines_is_an_incomplete_audit() -> None:
    """Exit 1 with nothing parseable means the run never reached the sources."""
    run = _stub_runner(
        {frozenset([_LIVE_FIXTURE]): MypyRun(1, "note: nothing here\n", "")}
    )
    problems = _live_debt_problems([_LIVE_FIXTURE], (), _DUMMY_CONFIG, run, ())

    _require(
        any("without a single error line" in p for p in problems),
        f"silent exit 1 accepted: {problems}",
    )


@pytest.mark.unit
def test_unexpected_invalid_package_fails_closed() -> None:
    """An invalid package outside PACKAGE_BLOCKED is an audit failure."""
    run = _stub_runner(
        {
            frozenset([_LIVE_FIXTURE]): MypyRun(
                1, f"mypy: error: {_GONE_FIXTURE} {INVALID_PACKAGE_MARKER}\n", ""
            )
        }
    )
    problems = _live_debt_problems([_LIVE_FIXTURE], (), _DUMMY_CONFIG, run, ())

    _require(
        any(INVALID_PACKAGE_MARKER in p for p in problems),
        f"unexpected invalid package read as clean: {problems}",
    )


@pytest.mark.unit
def test_recorded_package_blocker_must_stay_blocked() -> None:
    """A path recorded as blocked that mypy now scans would silently escape."""
    run = _stub_runner(
        {
            frozenset([_GONE_FIXTURE]): MypyRun(0, "", ""),
            frozenset([_LIVE_FIXTURE]): MypyRun(0, "", ""),
        }
    )
    problems = _live_debt_problems(
        [_LIVE_FIXTURE], (), _DUMMY_CONFIG, run, (_LIVE_FIXTURE,)
    )

    _require(
        any("package-blocked" in p and _LIVE_FIXTURE in p for p in problems),
        f"a path mypy no longer blocks stayed on the skip list: {problems}",
    )


@pytest.mark.unit
def test_removed_exclusion_still_reported_fails_closed() -> None:
    """Deleting an exclusion mypy still reports would hide live debt."""
    run = _stub_runner(
        {
            frozenset([_LIVE_FIXTURE, _GONE_FIXTURE]): MypyRun(
                1, _error_line(_GONE_FIXTURE + "adapter.py"), ""
            )
        }
    )
    removals = (RemovalAudit(_GONE_FIXTURE, AUDITED, "measured"),)
    problems = _live_debt_problems([_LIVE_FIXTURE], removals, _DUMMY_CONFIG, run, ())

    _require(
        any("removed exclusion" in p and _GONE_FIXTURE in p for p in problems),
        f"a still-reported removal passed the audit: {problems}",
    )


@pytest.mark.unit
def test_survivor_no_longer_reported_fails_closed() -> None:
    """A survivor with no error under it is stale debt and must be deleted."""
    run = _stub_runner(
        {frozenset([_LIVE_FIXTURE]): MypyRun(1, _error_line("src/other/module.py"), "")}
    )
    problems = _live_debt_problems([_LIVE_FIXTURE], (), _DUMMY_CONFIG, run, ())

    _require(
        any(_LIVE_FIXTURE in p and "no longer reports" in p for p in problems),
        f"a stale survivor passed the audit: {problems}",
    )


@pytest.mark.unit
def test_path_without_python_files_is_incomplete_not_clean() -> None:
    """An empty or missing root means the checkout is not the audited one."""
    run = _stub_runner(
        {frozenset([_LIVE_FIXTURE, _GONE_FIXTURE]): MypyRun(0, "", "")},
    )
    problems = _live_debt_problems(
        [_LIVE_FIXTURE, _ABSENT_FIXTURE],
        (RemovalAudit(_GONE_FIXTURE, AUDITED, "measured"),),
        _DUMMY_CONFIG,
        run,
        (),
    )

    _require(
        any(_ABSENT_FIXTURE in p and "no Python files" in p for p in problems),
        f"a path that could not be scanned read as clean: {problems}",
    )


@pytest.mark.unit
def test_audit_config_empties_excludes_and_keeps_repo_stubs(tmp_path: Path) -> None:
    """The audit config must match the search paths the CI gate measures with."""
    section = checker.tomllib.loads(
        _audit_config(tmp_path).read_text(encoding="utf-8")
    )["tool"]["mypy"]

    _require(
        section["exclude"] == [], f"audit config still excludes: {section['exclude']}"
    )
    _require(
        _search_paths_are_checkout_local(section),
        f"audit config lost the repository stubs: {section.get('mypy_path')!r}",
    )


@pytest.mark.unit
def test_complete_audit_of_a_live_survivor_and_a_dead_removal_is_clean() -> None:
    """The fail-closed rules must still accept a genuinely clean audit."""
    run = _stub_runner(
        {
            frozenset([_LIVE_FIXTURE, _GONE_FIXTURE]): MypyRun(
                1, _error_line(_LIVE_FIXTURE + "editor.py"), ""
            )
        }
    )
    removals = (RemovalAudit(_GONE_FIXTURE, AUDITED, "measured"),)
    problems = _live_debt_problems([_LIVE_FIXTURE], removals, _DUMMY_CONFIG, run, ())

    _require(problems == [], f"a valid audit was rejected: {problems}")


# ---------------------------------------------------------------------------
# Removal ledger completeness
# ---------------------------------------------------------------------------


def _configured_paths() -> list[str]:
    entries, _ = _real_budget()
    return [entry.path for entry in entries]


def _baseline_gate_target() -> str:
    """Return the target root the CI mypy baseline gate scans."""
    source = BASELINE_SCRIPT_PATH.read_text(encoding="utf-8")
    match = re.search(r'^DEFAULT_TARGET = "([^"]+)"', source, re.MULTILINE)
    if match is None:
        raise AssertionError("cannot resolve the CI mypy baseline target root")

    return match.group(1)


def _mypy_search_paths() -> list[str]:
    """Return module search paths mypy can reach files through."""
    data = checker.tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    raw = data["tool"]["mypy"].get("mypy_path", "")
    entries = raw if isinstance(raw, list) else str(raw).split(",")

    return [entry.strip().replace("\\", "/") for entry in entries if entry.strip()]


def _scan_roots() -> tuple[str, ...]:
    """Return every path root mypy can reach files through."""
    return (*STANDARD_MYPY_TARGETS, _baseline_gate_target(), *_mypy_search_paths())


def _code_quality_step_labels() -> list[str]:
    """Return the ``code-quality`` job's step identifiers in declaration order."""
    workflow = yaml.safe_load(CI_STANDARD_PATH.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["code-quality"]["steps"]

    return [str(step.get("uses") or step.get("name") or "") for step in steps]


@pytest.mark.unit
def test_removal_ledger_accounts_for_every_removed_exclusion() -> None:
    """Every path this batch deleted carries exactly one evidenced disposition."""
    configured = set(_configured_paths())
    ledger = [audit.path for audit in REMOVED_EXCLUSIONS]

    _require(len(ledger) == len(set(ledger)), f"duplicate ledger rows: {ledger}")
    _require(
        not (configured & set(ledger)),
        f"ledger rows still configured as exclusions: {sorted(configured & set(ledger))}",
    )
    _require(
        len(configured) + len(ledger) == PRE_CLIFF_EXCLUSION_COUNT,
        f"{len(configured)} survivors + {len(ledger)} ledger rows is not the "
        f"pre-cliff {PRE_CLIFF_EXCLUSION_COUNT}: an exclusion went out of the "
        "budget without a recorded disposition",
    )
    unexplained = [
        audit.path
        for audit in REMOVED_EXCLUSIONS
        if audit.disposition not in VALID_DISPOSITIONS or not audit.evidence.strip()
    ]
    _require(
        not unexplained,
        f"ledger rows without a valid evidenced disposition: {unexplained}",
    )


@pytest.mark.unit
def test_audited_removals_are_reachable_by_the_standard_invocation() -> None:
    """A path claimed as audited has to sit inside a root mypy is pointed at."""
    unreachable = [
        audit.path
        for audit in REMOVED_EXCLUSIONS
        if audit.disposition == AUDITED
        and not any(_is_under(audit.path.rstrip("/"), root) for root in _scan_roots())
    ]

    _require(
        not unreachable,
        f"recorded as audited but outside {_scan_roots()}: {unreachable}",
    )


@pytest.mark.unit
def test_out_of_scope_removals_are_unreachable_by_the_standard_invocation() -> None:
    """The out-of-scope excuse must still hold against the live mypy config."""
    roots = _scan_roots()
    reachable = [
        audit.path
        for audit in REMOVED_EXCLUSIONS
        if audit.disposition == OUT_OF_SCOPE
        and any(
            _is_under(audit.path.rstrip("/"), root)
            or _is_under(root, audit.path.rstrip("/"))
            for root in roots
        )
    ]

    _require(
        not reachable, f"declared out of scope yet reachable from {roots}: {reachable}"
    )


@pytest.mark.unit
def test_package_blocked_paths_are_still_configured_exclusions() -> None:
    """Skipping a path from the audit is only legal while it stays excluded."""
    configured = set(_configured_paths())

    _require(
        set(PACKAGE_BLOCKED) <= configured,
        f"package-blocked paths no longer excluded: {sorted(set(PACKAGE_BLOCKED) - configured)}",
    )


@pytest.mark.unit
def test_vendor_removal_matches_the_ci_checkout_policy() -> None:
    """vendor/ is populated in CI, so its removal rests on target roots only."""
    steps = _code_quality_step_labels()
    fetch = [
        index for index, label in enumerate(steps) if "fetch-pinned-tools" in label
    ]
    gates = [
        index
        for index, label in enumerate(steps)
        if label in {"MyPy Exclusion Budget", "MyPy Baseline"}
    ]

    _require(
        len(fetch) == 1 and len(gates) == 2,
        f"the mypy gates or the Tools fetch moved out of code-quality: {steps}",
    )
    _require(
        fetch[0] < min(gates),
        "vendor/ud-tools is no longer fetched before the mypy gates, which makes "
        "an empty submodule the only reason vendor/ looks clean",
    )
    _require(
        "path: vendor/ud-tools" in FETCH_TOOLS_ACTION_PATH.read_text(encoding="utf-8"),
        "the pinned Tools checkout no longer lands in vendor/ud-tools",
    )
    _require(
        any(
            audit.path == "vendor/" and audit.disposition == OUT_OF_SCOPE
            for audit in REMOVED_EXCLUSIONS
        ),
        "vendor/ must be recorded out of scope for the standard invocation, "
        "never as measured-clean in an uninitialised submodule",
    )
