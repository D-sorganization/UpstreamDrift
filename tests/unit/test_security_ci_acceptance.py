"""Issue #3844 security CI acceptance contract tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.unit


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_pip_audit_waivers_use_issue_schema() -> None:
    manifest = json.loads(_read("scripts/config/pip_audit_waivers.json"))

    assert manifest["schema_version"] == 1
    for waiver in manifest["waivers"]:
        assert {"vuln", "package", "reason", "tracked_in", "expires_on"} <= set(waiver)
        assert waiver["tracked_in"].startswith("#")


def test_pip_audit_waiver_packages_are_still_locked() -> None:
    """A waiver for a package no lockfile pins is stale and must be removed."""
    manifest = json.loads(_read("scripts/config/pip_audit_waivers.json"))
    locked = {
        match.group(1).lower().replace("_", "-")
        for lock in ("requirements.lock", "requirements-dev.lock")
        for match in re.finditer(r"^([A-Za-z0-9_.-]+)==", _read(lock), re.MULTILINE)
    }

    stale = sorted(
        w["package"]
        for w in manifest["waivers"]
        if w["package"].lower().replace("_", "-") not in locked
    )
    assert not stale, f"waivers for packages absent from the locks: {stale}"


def test_standard_ci_runs_blocking_semgrep_and_trivy() -> None:
    workflow = _read(".github/workflows/ci-standard.yml")
    trivy_test = _read("tests/security/test_no_secrets_in_tree.py")

    assert "semgrep --config p/python --config p/security-audit" in workflow
    assert "--config p/owasp-top-ten --error" in workflow
    assert "aquasecurity/trivy-action@" in workflow
    assert "scan-type: fs" in workflow
    # Accept either YAML quote style — prettier normalises scalars and the
    # behaviour of exit-code 1 (fail the build on findings) is identical.
    assert ('exit-code: "1"' in workflow) or ("exit-code: '1'" in workflow)
    assert "trivy" in trivy_test
    assert '"fs"' in trivy_test


def test_standard_ci_uses_locked_python_dependencies_for_dev_and_audit() -> None:
    workflow = _read(".github/workflows/ci-standard.yml")
    makefile = _read("Makefile")
    dev_lock = _read("requirements-dev.lock")

    assert "requirements*.lock" in workflow
    assert (
        "python3 -m piptools compile --extra dev --extra gui-test "
        "-o requirements-dev.lock pyproject.toml"
    ) in makefile
    assert (
        "python -m pip install --no-cache-dir --ignore-installed -r requirements-dev.lock"
        in workflow
    )
    assert (
        "python3 -m pip install --no-cache-dir --ignore-installed -r requirements.lock"
        in workflow
    )
    assert 'python -m pip install --no-cache-dir --no-deps -e ".[dev]"' in workflow
    assert (
        '"$python" -m pip install --no-cache-dir --no-deps -e ".[gui-test]"' in workflow
    )
    assert "-c requirements-dev.lock" not in workflow

    # OSV, not the default PyPI/ESMS advisory source: the PyPI API reported no
    # findings on a lock that OSV reports mako 1.3.12 against (RM#3193 Phase 0).
    assert (
        '"$audit_python" -m pip_audit --timeout 60 --vulnerability-service osv '
        "-r requirements-dev.lock "
        "--format json "
        "--output pip-audit-report.json"
    ) in workflow
    assert (
        '"$audit_python" -m pip_audit --timeout 60 --vulnerability-service osv '
        "-r requirements-dev.lock "
        '"${pip_audit_waiver_flags[@]}"'
    ) in workflow
    assert (
        "python -m pip_audit --timeout 60 --vulnerability-service osv "
        "-r requirements.lock"
    ) in workflow

    assert 'pip install --no-cache-dir -e ".[dev]"' not in workflow
    assert 'pip install --no-cache-dir -e ".[dev,gui-test]"' not in workflow
    assert "pip-audit\n" not in workflow

    for package in ("pyqt6==", "pyqt6-qt6==", "pyqt6-sip==", "pytest-qt=="):
        assert package in dev_lock.lower()

    assert "idna==3.18" in dev_lock
    assert "idna==3.11" not in dev_lock
    assert "pygments==2.20.0" in dev_lock
    assert "pygments==2.19.2" not in dev_lock


def test_ci_long_running_gates_emit_heartbeat_logs() -> None:
    standard = _read(".github/workflows/ci-standard.yml")
    optional = _read(".github/workflows/ci-optional-stack.yml")

    assert "- name: Setup Node for UI audit" in standard
    assert 'node-version: "24"' in standard
    assert "npm run test:run -- --testTimeout=15000" in standard
    assert 'run_with_heartbeat "pip-audit JSON report"' in standard
    assert 'run_with_heartbeat "pip-audit waiver-enforced scan"' in standard
    assert 'run_with_heartbeat "core pytest lane"' in standard
    assert 'run_with_heartbeat "optional-stack unit target $target"' in optional
    assert "still running at $(date -u +%H:%M:%SZ)" in standard
    assert "still running at $(date -u +%H:%M:%SZ)" in optional


def test_standard_ci_shell_continuations_are_not_split_by_blank_lines() -> None:
    workflow = _read(".github/workflows/ci-standard.yml")
    lines = workflow.splitlines()

    blank_continuations = [
        line_number
        for line_number, line in enumerate(lines[:-1], start=1)
        if line.rstrip().endswith("\\") and not lines[line_number].strip()
    ]

    assert blank_continuations == []


def test_docker_security_scan_blocks_high_and_critical() -> None:
    workflow = _read(".github/workflows/docker-security-scan.yml")
    parsed = yaml.safe_load(workflow)
    steps = parsed["jobs"]["trivy-scan"]["steps"]
    sarif_scan = next(
        step for step in steps if step["name"] == "Run Trivy vulnerability scanner"
    )
    table_scan = next(
        step
        for step in steps
        if step["name"] == "Run Trivy (table output for PR comments)"
    )

    # PR #16437 runs the installer-provided Trivy CLI against the exported
    # image tarball instead of the trivy-action (a loaded image is not
    # reliably visible under the shared docker-container builder). The
    # blocking contract is unchanged: both scans gate on CRITICAL,HIGH,
    # the SARIF scan never fails and reports unfixed findings, and the
    # table scan fails while ignoring CVEs with no fixed version.
    sarif_run = str(sarif_scan.get("run", ""))
    table_run = str(table_scan.get("run", ""))
    assert "--severity CRITICAL,HIGH" in sarif_run
    assert "--severity CRITICAL,HIGH" in table_run
    assert "SARIF scan above still reports unfixed OS findings" in workflow
    assert "--exit-code 0" in sarif_run
    assert "--ignore-unfixed" not in sarif_run
    assert "--exit-code 1" in table_run
    assert "--ignore-unfixed" in table_run
    assert "--vuln-type os,library" in table_run


def test_codeowners_has_two_owners_for_critical_paths() -> None:
    codeowners = _read(".github/CODEOWNERS")
    required_paths = {".github/workflows/", "scripts/", "/src/"}
    owners_by_path: dict[str, set[str]] = {}

    for raw_line in codeowners.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        owners_by_path[parts[0]] = {part for part in parts[1:] if part.startswith("@")}

    for path in required_paths:
        assert len(owners_by_path.get(path, set())) >= 2


def _assert_acyclic(value: object, key: str, depth: int = 0) -> None:
    """Recursively reject cyclic structures (DbC, spec §5).

    Raises RecursionError on cyclic input rather than swallowing it.
    """
    if depth > 100:
        raise RecursionError(f"cyclic or excessively nested structure at {key!r}")
    if isinstance(value, dict):
        for child in value.values():
            _assert_acyclic(child, key, depth + 1)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _assert_acyclic(child, key, depth + 1)


def _require_str(value: object, key: str) -> str:
    """Return value if it is a str; bool/NaN/inf/other types raise TypeError."""
    _assert_acyclic(value, key)
    if isinstance(value, bool) or not isinstance(value, str):
        raise TypeError(f"{key} must be str, got {type(value).__name__}: {value!r}")
    return value


def _require_mapping(value: object, key: str) -> dict:
    _assert_acyclic(value, key)
    if isinstance(value, bool) or not isinstance(value, dict):
        raise TypeError(f"{key} must be dict, got {type(value).__name__}: {value!r}")
    return value


def _semgrep_job_condition(parsed: object) -> str:
    workflow = _require_mapping(parsed, "workflow")
    jobs = _require_mapping(workflow.get("jobs"), "jobs")
    job = _require_mapping(jobs.get("security-scans"), "jobs.security-scans")
    return _require_str(job.get("if"), "jobs.security-scans.if")


def _semgrep_step_text(workflow_text: str) -> str:
    _require_str(workflow_text, "workflow_text")
    start = workflow_text.index("- name: Semgrep SAST Scan")
    end = workflow_text.index("# SECURITY: Bandit", start)
    return workflow_text[start:end]


def test_semgrep_job_runs_on_merge_group_for_code_changes() -> None:
    parsed = yaml.safe_load(_read(".github/workflows/ci-standard.yml"))
    cond = _semgrep_job_condition(parsed)
    assert "merge_group" in cond
    assert "push" in cond
    assert "pull_request" in cond
    assert "changed-paths.outputs.code" in cond


def test_semgrep_gate_exception_covers_merge_group() -> None:
    workflow = _read(".github/workflows/ci-standard.yml")
    line = next(
        ln
        for ln in workflow.splitlines()
        if '"$job" = "security-scans"' in ln and "EVENT_NAME" in ln
    )
    assert "merge_group" in line
    assert "push" in line
    assert "pull_request" in line


def test_semgrep_rule_set_identical_across_event_branches() -> None:
    step = _semgrep_step_text(_read(".github/workflows/ci-standard.yml"))
    configs = re.findall(r"semgrep --config (\S+) --config (\S+) --config (\S+)", step)
    assert configs
    assert len(set(configs)) == 1
    assert set(configs[0][0:1]) == {"p/python"}


def test_semgrep_target_globs_identical_across_branches() -> None:
    step = _semgrep_step_text(_read(".github/workflows/ci-standard.yml"))
    blocks = re.findall(
        r"git diff --name-only[^\n]*-- \\\n((?:[^\n]*\n)+?)\s*\)",
        step,
    )
    assert len(blocks) >= 3, f"expected >=3 semgrep diff blocks, got {len(blocks)}"
    pattern_sets = [set(re.findall(r"'([^']+)'", block)) for block in blocks[:3]]
    assert pattern_sets[0] == pattern_sets[1] == pattern_sets[2]
    assert len(pattern_sets[0]) == 10


def test_semgrep_condition_helper_rejects_forged_records() -> None:
    # bool where str expected, NaN/inf float, and wrong types -> TypeError
    for forged in (True, float("nan"), float("inf"), 42, None, ["x"]):
        with pytest.raises(TypeError):
            _require_str(forged, "jobs.security-scans.if")
    with pytest.raises(TypeError):
        _semgrep_job_condition({"jobs": {"security-scans": {"if": True}}})
    with pytest.raises(TypeError):
        _semgrep_job_condition({"jobs": {"security-scans": {"if": 3.5}}})
    with pytest.raises(TypeError):
        _semgrep_job_condition({"jobs": []})
    # Cyclic structure must surface RecursionError, not be swallowed.
    cyclic: dict = {}
    cyclic["self"] = cyclic
    with pytest.raises(RecursionError):
        _require_str(cyclic, "jobs.security-scans.if")


def test_branch_protection_contract_is_documented() -> None:
    doc = _read("docs/operations/branch-protection.md")

    required_terms = [
        "CODEOWNERS",
        "ci-standard",
        "up-to-date with `main`",
        "linear history",
        "Tags `v*.*.*`",
        "Force-push to `main` is denied",
    ]
    for term in required_terms:
        assert term in doc

    assert re.search(r"at least one approving review", doc, re.IGNORECASE)
