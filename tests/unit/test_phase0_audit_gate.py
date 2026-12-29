"""RM#3193 Phase 0 — dependency-advisory gate contracts.

These tests pin three properties that the Phase 0 audit found missing on
``main``:

1. ``pip-audit`` must query the OSV advisory database. The default PyPI/ESMS
   source returned **zero** findings on a lockfile that OSV reports as
   containing ``mako 1.3.12`` (PYSEC-2026-4243 / GHSA-5639-2j2p-m4mx), so the
   check was green because it was blind, not because the tree was clean.
2. The pinned Mako must actually be past the fixed release — the floor in
   ``pyproject.toml`` existed specifically to stop pip-audit resolving
   vulnerable transitive releases, but was never raised when the advisory
   landed on that exact version.
3. Rust dependencies need a blocking advisory gate. ``ci-standard.yml`` had no
   ``cargo audit`` step at all, and the sibling Tools repository gates its
   step on Rust files changing, which means an advisory published against an
   untouched dependency never trips anything.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.unit

# First rusqlite release whose bundled SQLite clears RUSTSEC-2026-0459.
RUSQLITE_ADVISORY_FLOOR = (0, 41)


def _read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def _load_script_module(name: str):
    script_path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _workflow() -> dict:
    return yaml.safe_load(_read(".github/workflows/ci-standard.yml"))


def test_every_pip_audit_invocation_uses_the_osv_advisory_source() -> None:
    """A pip-audit gate is only as good as the database it asks."""
    workflow = _read(".github/workflows/ci-standard.yml")
    invocations = [
        line.strip() for line in workflow.splitlines() if "-m pip_audit " in line
    ]

    assert len(invocations) >= 2, (
        "expected both the dev-lock and runtime-lock pip-audit call sites "
        f"to be present, found {len(invocations)}"
    )
    unhardened = [
        line for line in invocations if "--vulnerability-service osv" not in line
    ]
    assert not unhardened, (
        f"pip-audit calls still on the default PyPI source: {unhardened}"
    )


def test_pinned_mako_is_past_the_path_traversal_fix() -> None:
    """GHSA-5639-2j2p-m4mx is fixed in Mako 1.4.2; the locks must not pin 1.3.x."""
    for lock in ("requirements.lock", "requirements-dev.lock"):
        body = _read(lock)
        pinned = re.search(r"^mako==(\S+)", body, re.MULTILINE | re.IGNORECASE)
        assert pinned is not None, f"{lock} does not pin mako"
        parts = tuple(int(x) for x in pinned.group(1).split(".")[:3])
        assert parts >= (1, 4, 2), f"{lock} pins vulnerable mako=={pinned.group(1)}"
        assert "1.3.12" not in pinned.group(1)

    pyproject = _read("pyproject.toml")
    floor = re.search(r'"Mako>=([\d.]+)"', pyproject)
    assert floor is not None, "pyproject.toml lost its direct Mako floor"
    assert tuple(int(x) for x in floor.group(1).split(".")) >= (1, 4, 2), (
        f"pyproject Mako floor >= {floor.group(1)} still permits the vulnerable release"
    )

    # environment.yml is generated from pyproject by `make sync-deps`, and the
    # dependency-consistency job fails on any drift, so it must carry the floor.
    assert f"- Mako>={floor.group(1)}" in _read("environment.yml"), (
        "environment.yml does not carry the pyproject Mako floor"
    )


def test_ci_standard_runs_a_blocking_cargo_audit_gate() -> None:
    """A cargo audit step only protects the tree if it runs unconditionally and
    its result is aggregated into the one required branch-protection check."""
    workflow = _workflow()
    assert "rust-advisory-audit" in workflow["jobs"], (
        "ci-standard.yml has no cargo advisory audit job"
    )
    job = workflow["jobs"]["rust-advisory-audit"]

    assert "rust-advisory-audit" in workflow["jobs"]["quality-gate"]["needs"], (
        "the advisory audit is not aggregated into the required quality-gate, "
        "so it can report red without ever blocking a merge (#13364)"
    )
    # `security-scans` is skipped on fast-tier PRs; the advisory gate must not be.
    assert "security-scans" not in str(job.get("needs", "")), (
        "the advisory audit inherits security-scans' fast-tier skip"
    )
    # Only the first checkout attempt may tolerate failure: its fail-closed retry
    # decides the job (#17831, tests/ci/test_ci_checkout_retry_17831.py).
    strict_steps = [
        step
        for step in job["steps"]
        if isinstance(step, dict)
        and not (
            step.get("id") == "checkout"
            and str(step.get("uses", "")).startswith("actions/checkout@")
        )
    ]
    for gate in (job, *strict_steps):
        assert gate.get("continue-on-error") is not True, (
            "cargo audit must fail the build; continue-on-error recreates the "
            "blind-green gate this issue is about"
        )

    audit_steps = [
        step
        for step in job["steps"]
        if isinstance(step, dict) and "cargo audit" in str(step.get("run", ""))
    ]
    assert audit_steps, "no step in rust-advisory-audit runs cargo audit"
    for step in audit_steps:
        body = str(step["run"])
        assert "has_changes" not in str(step.get("if", "")), (
            "cargo audit gated on Rust files changing never re-runs when RustSec "
            "publishes an advisory against an untouched dependency"
        )
        assert "cargo generate-lockfile" in body, (
            "Cargo.lock is not tracked in this repository, so cargo audit needs "
            "an explicit lockfile or it audits nothing"
        )


def test_silent_failure_guard_covers_cargo_audit(tmp_path: Path) -> None:
    """The workflow guard that bans ``pip-audit || echo`` must ban it for
    cargo audit too, otherwise the new gate can be defanged silently."""
    module = _load_script_module("check_workflows_no_silent_failures")
    workflow = tmp_path / "rust-audit.yml"
    workflow.write_text(
        """
name: ci
jobs:
  scan:
    steps:
      - name: Security Audit (cargo-audit)
        run: |
          cargo audit || echo "advisories noted"
""",
        encoding="utf-8",
    )

    patterns = {violation.pattern for violation in module.find_violations([workflow])}
    assert "masked-scanner-failure" in patterns, (
        "cargo audit is not covered by the masked-scanner rule"
    )


def test_rusqlite_pins_are_uniform_and_clear_the_advisory_floor() -> None:
    """libsqlite3-sys declares ``links = "sqlite3"``, so the workspace cannot
    hold two rusqlite majors — and every member must sit past 0.41."""
    requirements = {
        match.group(1)
        for manifest in ROOT.glob("rust_core/*/Cargo.toml")
        for match in [
            re.search(
                r'^rusqlite\s*=\s*\{[^}]*version\s*=\s*"([^"]+)"',
                manifest.read_text(encoding="utf-8"),
                re.MULTILINE,
            )
        ]
        if match
    }

    assert requirements, "no rusqlite dependency found under rust_core/"
    assert len(requirements) == 1, (
        f"rusqlite is pinned inconsistently across the workspace: {sorted(requirements)}"
    )
    requirement = requirements.pop()
    match = re.match(r"\^?0\.(\d+)", requirement)
    assert match is not None, f"unexpected rusqlite requirement {requirement!r}"
    assert (0, int(match.group(1))) >= RUSQLITE_ADVISORY_FLOOR, (
        f"rusqlite {requirement} predates the RUSTSEC-2026-0459 fix (needs >= 0.41)"
    )
