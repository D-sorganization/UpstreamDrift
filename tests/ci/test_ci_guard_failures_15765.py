"""CI guards must fail closed on workflow, quality, and OSV crashes (#15765)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_STANDARD = REPO_ROOT / ".github/workflows/ci-standard.yml"
OSV_MONITOR = REPO_ROOT / ".github/workflows/security-osv-monitor.yml"
DOCKER_SCAN = REPO_ROOT / ".github/workflows/docker-security-scan.yml"
OSV_SCANNER_GO = (1, 25, 5)
DOCKER_SCAN_PATHS = (
    "requirements*.lock",
    "Cargo.toml",
    "Cargo.lock",
    "ui/package*.json",
    "Dockerfile.*",
)
CLASSIFIER = REPO_ROOT / "scripts/ci/classify_event_tier.py"
TRIAGE = REPO_ROOT / "scripts/security/triage_osv_findings.py"
QUALITY_RUNNER = REPO_ROOT / "scripts/ci/run_code_quality_check.py"


def _load_module(name: str, path: Path) -> Any:
    """Load a repository script by path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _step(workflow_path: Path, job: str, name: str) -> dict[str, Any]:
    """Return one named step from a workflow job."""
    loaded = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    found = next(
        step for step in loaded["jobs"][job]["steps"] if step.get("name") == name
    )
    if not isinstance(found, dict):
        raise AssertionError(f"missing step {name!r}")
    return found


def test_push_paths_ignore_matches_docs_only_patterns() -> None:
    """A ``.github`` push to main must still run CI Standard."""
    classifier = _load_module("classify_event_tier_15765", CLASSIFIER)
    loaded = yaml.safe_load(CI_STANDARD.read_text(encoding="utf-8"))
    triggers = loaded.get(True, loaded.get("on"))
    ignored = triggers["push"]["paths-ignore"]
    assert ignored == list(classifier.DOCS_ONLY_PATTERNS)
    assert ".github/**" not in ignored


def test_security_scans_run_on_push_to_main() -> None:
    """A push to main must run the scanners even though push is the fast tier."""
    loaded = yaml.safe_load(CI_STANDARD.read_text(encoding="utf-8"))
    condition = loaded["jobs"]["security-scans"]["if"]
    assert "needs.changed-paths.outputs.tier == 'full'" in condition
    assert "github.event_name == 'push'" in condition


def test_code_quality_check_propagates_its_exit_status() -> None:
    """The code-quality step must not turn checker failures into warnings."""
    script = str(_step(CI_STANDARD, "code-quality", "Code Quality Check")["run"])
    assert "set -euo pipefail" in script
    assert "run_code_quality_check.py" in script
    assert "||" not in script


def test_osv_export_distinguishes_findings_from_crashes() -> None:
    """OSV exit 1 stays reportable and any higher status fails the monitor."""
    script = str(
        _step(OSV_MONITOR, "osv-monitor", "Export OSV JSON for SLA triage")["run"]
    )
    assert "|| true" not in script
    assert "--classify-exit" in script
    assert '[ "$scan_class" = "crash" ]' in script
    assert '[ "$triage_class" = "crash" ]' in script
    assert 'exit "$scan_status"' in script
    assert 'exit "$triage_status"' in script
    scanner_call = script.split("scan_class=$(", 1)[1].split(")", 1)[0]
    assert "--osv-json osv-results.json" in scanner_call


def test_osv_crash_evidence_is_uploaded_even_when_the_export_fails() -> None:
    """A crash must keep its report: the artifact step runs on failure (#15765)."""
    step = _step(OSV_MONITOR, "osv-monitor", "Upload OSV triage summary")
    assert step.get("if") == "always()"
    paths = str(step["with"]["path"])
    assert "osv-results.json" in paths
    assert "osv-triage.jsonl" in paths


def test_only_the_scanner_action_step_continues_on_error() -> None:
    """continue-on-error stays confined to the non-authoritative action step.

    The action cannot publish the scanner exit code, so it may be tolerant.
    Every later step must propagate failure or the monitor swallows crashes
    again (#15765).
    """
    loaded = yaml.safe_load(OSV_MONITOR.read_text(encoding="utf-8"))
    tolerant = [
        str(step.get("name") or step.get("uses"))
        for step in loaded["jobs"]["osv-monitor"]["steps"]
        if step.get("continue-on-error")
    ]
    assert len(tolerant) == 1
    assert tolerant[0].startswith("Run OSV scanner action")


def _go_version(workflow_path: Path) -> tuple[int, ...]:
    """Return the setup-go version pinned by an OSV monitor workflow."""
    loaded = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    step = next(
        item
        for item in loaded["jobs"]["osv-monitor"]["steps"]
        if str(item.get("uses", "")).startswith("actions/setup-go@")
    )
    return tuple(int(part) for part in str(step["with"]["go-version"]).split("."))


def test_osv_monitor_go_can_build_the_pinned_scanner() -> None:
    """osv-scanner v2.3.1 needs Go 1.25.5; an older pin exits 1 with no report."""
    assert _go_version(OSV_MONITOR) >= OSV_SCANNER_GO


def test_classify_exit_without_a_report_is_a_crash(tmp_path: Path) -> None:
    """Exit 1 and a missing JSON report is a scanner crash, not a finding."""
    result = subprocess.run(
        [
            sys.executable,
            str(TRIAGE),
            "--classify-exit",
            "1",
            "--osv-json",
            str(tmp_path / "osv-results.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "crash"


def test_classify_exit_with_a_report_stays_a_finding(tmp_path: Path) -> None:
    """Exit 1 with a written report remains a vulnerability finding."""
    report = tmp_path / "osv-results.json"
    report.write_text("{}\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(TRIAGE),
            "--classify-exit",
            "1",
            "--osv-json",
            str(report),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "vulnerabilities"


def test_docker_security_scan_covers_lockfiles_and_dockerfiles() -> None:
    """Lockfiles, Cargo, UI manifests, and Dockerfile.* must trigger the scan."""
    loaded = yaml.safe_load(DOCKER_SCAN.read_text(encoding="utf-8"))
    triggers = loaded.get(True, loaded.get("on"))
    for event in ("push", "pull_request"):
        paths = triggers[event]["paths"]
        missing = [pattern for pattern in DOCKER_SCAN_PATHS if pattern not in paths]
        assert missing == [], event


def test_classify_osv_exit_separates_findings_from_crashes() -> None:
    """Exit 0 is clean, exit 1 is a finding, and every other status is a crash."""
    triage = _load_module("triage_osv_findings_15765", TRIAGE)
    assert [triage.classify_osv_exit(status) for status in (0, 1, 2, 127)] == [
        "clean",
        "vulnerabilities",
        "crash",
        "crash",
    ]
    with pytest.raises(TypeError, match="status must be an int"):
        triage.classify_osv_exit(True)


def _run_triage(argument: str, value: str) -> subprocess.CompletedProcess[str]:
    """Run the OSV triage CLI and return the completed process."""
    return subprocess.run(
        [sys.executable, str(TRIAGE), argument, value],
        capture_output=True,
        text=True,
        check=False,
    )


def test_triage_crash_exits_above_the_finding_status(tmp_path: Path) -> None:
    """A missing OSV report is a tool crash, not a vulnerability finding."""
    assert _run_triage("--osv-json", str(tmp_path / "missing.json")).returncode > 1


def test_triage_findings_remain_exit_one(tmp_path: Path) -> None:
    """Summarized findings stay on exit 1 so the monitor can publish them."""
    report = tmp_path / "osv.json"
    report.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "packages": [
                            {
                                "package": {"name": "numpy"},
                                "vulnerabilities": [{"id": "GHSA-test"}],
                            }
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result = _run_triage("--osv-json", str(report))
    assert result.returncode == 1
    assert "GHSA-test" in result.stdout


def _checker_stub(directory: Path, status: int) -> Path:
    """Write a checker stub that exits with ``status``."""
    stub = directory / f"checker_{status}.py"
    stub.write_text(f"import sys\nraise SystemExit({status})\n", encoding="utf-8")
    return stub


@pytest.mark.parametrize("status", [1, 0])
def test_code_quality_runner_preserves_checker_status(
    tmp_path: Path, status: int
) -> None:
    """The runner's exit status is the checker status, including zero."""
    sample = tmp_path / "sample.py"
    sample.write_text("x = 1\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(QUALITY_RUNNER),
            "--checker",
            str(_checker_stub(tmp_path, status)),
            "--changed-file",
            str(sample),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == status, result.stderr


SECRET_COUNTER = REPO_ROOT / "scripts/ci/count_detect_secrets.py"


def test_secret_scan_step_fails_closed_on_a_scanner_crash() -> None:
    """A detect-secrets crash must fail the step instead of reporting clean.

    ``detect-secrets scan`` exits 0 even when it records findings, so any
    non-zero status is a tool crash. The old ``|| true`` masked that crash,
    and the ``2>/dev/null || echo "0"`` count fallback turned an unreadable
    report into "zero secrets found" (#15765).
    """
    script = str(
        _step(CI_STANDARD, "security-scans", "Secret Scanning (detect-secrets)")["run"]
    )
    assert "set -euo pipefail" in script
    assert "/tmp/secrets-baseline.json || true" not in script
    assert '|| echo "0"' not in script
    assert "scripts/ci/count_detect_secrets.py" in script


def test_secret_scan_passes_no_baseline_to_the_scanner() -> None:
    """``--baseline /dev/null`` makes detect-secrets exit 2, not run clean.

    ``--only-allowlisted`` returns before any baseline is loaded, yet argparse
    still validates the flag with ``os.path.isfile``. On the Windows
    self-hosted runner Git Bash rewrites ``/dev/null`` to ``nul``, which is not
    a file, so the scan aborts with "Invalid path: nul". The failure was
    invisible until this PR stopped masking the exit status (#15765).
    """
    script = str(
        _step(CI_STANDARD, "security-scans", "Secret Scanning (detect-secrets)")["run"]
    )
    assert "--baseline /dev/null" not in script


def test_detect_secrets_count_reads_every_result_set() -> None:
    """The counter sums the findings recorded for each scanned file."""
    counter = _load_module("count_detect_secrets_15765", SECRET_COUNTER)
    payload = {"results": {"a.py": [{"type": "Secret Keyword"}], "b.py": []}}
    assert counter.count_secrets(payload) == 1


@pytest.mark.parametrize(
    "payload",
    [[], {}, {"results": []}, {"results": {"a.py": "not-a-list"}}],
)
def test_detect_secrets_count_rejects_malformed_reports(payload: object) -> None:
    """A report outside the documented shape is a crash, not a clean scan."""
    counter = _load_module("count_detect_secrets_shape_15765", SECRET_COUNTER)
    with pytest.raises(TypeError):
        counter.count_secrets(payload)


def test_detect_secrets_counter_prints_the_count(tmp_path: Path) -> None:
    """A readable report prints its total and exits zero."""
    report = tmp_path / "secrets.json"
    report.write_text(json.dumps({"results": {"a.py": [{}, {}]}}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SECRET_COUNTER), str(report)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"


@pytest.mark.parametrize("content", [None, "", "{not json", '{"results": 3}'])
def test_detect_secrets_counter_fails_closed(
    tmp_path: Path, content: str | None
) -> None:
    """A missing or malformed report exits non-zero instead of printing zero."""
    report = tmp_path / "secrets.json"
    if content is not None:
        report.write_text(content, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SECRET_COUNTER), str(report)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "detect-secrets report" in result.stderr


def test_python_paths_skip_the_test_corpus() -> None:
    """Changed test modules are not product inputs to the quality checker.

    The test corpus embeds the banned strings it asserts on. Scanning those
    files fails a review diff that only touched the tests.
    """
    runner = _load_module("run_code_quality_check_product_paths", QUALITY_RUNNER)
    assert runner.python_paths(
        [
            "src/tools/model_explorer/gui.py",
            "tests/tools/test_code_quality_check.py",
            "README.md",
        ]
    ) == ["src/tools/model_explorer/gui.py"]


def test_review_events_diff_and_other_events_audit_the_tree() -> None:
    """Pull requests and merge groups diff; other events keep the full audit."""
    runner = _load_module("run_code_quality_check_15765", QUALITY_RUNNER)
    assert runner.CHECKER == REPO_ROOT / "src/tools/code_quality_check.py"
    cases = {
        ("pull_request", "main", "", ""): "origin/main",
        ("merge_group", "", "", "abc123"): "abc123",
        ("schedule", "", "", ""): None,
        ("push", "", "0" * 40, ""): None,
    }
    for (event, base_ref, before_sha, merge_base), expected in cases.items():
        assert (
            runner.diff_base_for_event(
                event,
                base_ref=base_ref,
                before_sha=before_sha,
                merge_group_base_sha=merge_base,
            )
            == expected
        )
    with pytest.raises(ValueError, match="pull_request requires base_ref"):
        runner.diff_base_for_event(
            "pull_request",
            base_ref="",
            before_sha="",
            merge_group_base_sha="",
        )


def _git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return its stripped stdout."""
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


def test_changed_files_ignore_main_side_changes_since_divergence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A branch behind main must not audit files main changed (#16806).

    The two-dot diff against the ``origin/main`` tip lists every file main
    touched since the branch diverged as if the PR changed it, so the
    checker audits untouched files and fails every stale ready PR. The
    review diff must be anchored at the merge base.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "shared.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "untouched.py").write_text("y = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    _git(repo, "checkout", "-qb", "pr-branch")
    (repo / "pr_file.py").write_text("z = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "pr change")
    pr_head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    (repo / "untouched.py").write_text("y = 2\n", encoding="utf-8")
    (repo / "main_only.py").write_text("w = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "main advances")
    main_tip = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", pr_head)

    runner = _load_module("run_code_quality_check_stale_base", QUALITY_RUNNER)
    monkeypatch.setattr(runner, "REPO_ROOT", repo)
    assert runner.changed_python_files(main_tip) == ["pr_file.py"]


SECRET_SCANNER = REPO_ROOT / "scripts/ci/scan_detect_secrets.py"


def test_secret_scan_step_delegates_to_the_in_process_driver() -> None:
    """The step must use the driver, never an argv-sized scanner invocation.

    detect-secrets 1.5.0 crashes on zero-byte files (``zip(*[])``), and the
    full tracked-path list overflows the Windows 32 KiB command line, so the
    step goes through a driver that drops empty targets and calls the pinned
    library in-process (#16409).
    """
    script = str(
        _step(CI_STANDARD, "security-scans", "Secret Scanning (detect-secrets)")["run"]
    )
    assert "scripts/ci/scan_detect_secrets.py" in script
    assert "detect-secrets scan" not in script
    assert "--exclude-files" not in script


def test_detect_secrets_driver_skips_zero_byte_files(tmp_path: Path) -> None:
    """Empty targets are dropped; the scanner crashes on them (#16409)."""
    scanner = _load_module("scan_detect_secrets_empty_15765", SECRET_SCANNER)
    empty = tmp_path / "empty.py"
    empty.write_text("", encoding="utf-8")
    filled = tmp_path / "filled.py"
    filled.write_text("x = 1\n", encoding="utf-8")
    missing = tmp_path / "missing.py"
    assert scanner.scannable([str(empty), str(filled), str(missing)]) == [str(filled)]
    not_strings: list[Any] = [filled]
    with pytest.raises(TypeError, match="string"):
        scanner.scannable(not_strings)


def test_detect_secrets_driver_reports_allowlisted_lines_in_process(
    tmp_path: Path,
) -> None:
    """A pragma'd secret is reported without ever building a scanner argv."""
    pytest.importorskip("detect_secrets")
    scanner = _load_module("scan_detect_secrets_api_15765", SECRET_SCANNER)
    target = tmp_path / "leak.py"
    # Assemble the pragma at runtime: a literal `pragma: allowlist secret` on
    # a line holding a credential makes the whole-tree merge_group scan report
    # this test module itself (#16409).
    pragma = "# pragma: allowlist" + " secret"
    target.write_text(
        f'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"  {pragma}\n',
        encoding="utf-8",
    )
    report = scanner.scan([str(target)])
    assert report["results"][str(target)]


def test_detect_secrets_driver_fails_closed_on_a_scanner_error(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    """An unexpected scanner failure exits 2 and writes no report (#15765)."""
    scanner = _load_module("scan_detect_secrets_fail_15765", SECRET_SCANNER)
    assert not hasattr(scanner, "SCANNER_ARGS"), "no scanner argv is needed in-process"
    target = tmp_path / "filled.py"
    target.write_text("x = 1\n", encoding="utf-8")
    report = tmp_path / "report.json"

    def explode(_targets: object) -> object:
        raise RuntimeError("scanner crashed")

    monkeypatch.setattr(scanner, "scan", explode)
    assert scanner.main(["--report", str(report), str(target)]) == 2
    assert "::error::" in capsys.readouterr().err
    assert not report.exists()


def test_detect_secrets_driver_fails_closed_on_unreadable_target(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    """A target whose metadata cannot be read is a crash, not a skipped file."""
    scanner = _load_module("scan_detect_secrets_unreadable_15765", SECRET_SCANNER)
    target = tmp_path / "unreadable.py"
    target.write_text("x = 1\n", encoding="utf-8")
    report = tmp_path / "report.json"

    original_is_file = Path.is_file

    def unreadable_is_file(self: Path) -> bool:
        if self.resolve() == target.resolve():
            raise PermissionError(13, "permission denied")
        return original_is_file(self)

    monkeypatch.setattr(Path, "is_file", unreadable_is_file)
    assert scanner.main(["--report", str(report), str(target)]) == 2
    assert "::error::" in capsys.readouterr().err
    assert not report.exists()


def test_allowlist_pragmas_do_not_mark_public_hex_action_pins() -> None:
    """Allowlist verification re-flags any 40-hex literal it is pointed at.

    ``detect_secrets scan --only-allowlisted`` disables the inline allowlist
    filter on purpose, so a pragma on a public commit SHA makes the
    whole-tree merge_group step fail (#16409). Keep such pins unpragma'd.
    """
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{number}"
        for path in (REPO_ROOT / "tests").rglob("*.py")
        for number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        )
        if "pragma: allowlist secret" in line
        and any(
            len(piece) == 40 and all(char in "0123456789abcdefABCDEF" for char in piece)
            for piece in line.replace('"', " ").split()
        )
    ]
    assert offenders == []
