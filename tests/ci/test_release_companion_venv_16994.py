"""Release companion jobs provision one job-local venv, never the base Python (UD #16994).

``.github/workflows/release.yml`` ran ``python3 -m pip install`` in
``companion-protected-main`` and ``record-companion-release``. On the
Debian-family fleet runners the ``python3`` that resolves first is the
externally managed system interpreter, so PEP 668 rejects the install and both
jobs die before any companion bundle is built, verified or acquired — which is
what keeps the main-branch release workflow red.

The contract pinned here is the repository's approved job-local virtualenv
pattern (``ci-standard.yml``'s local-only guard): the job creates one venv,
installs the same pinned dependencies with that venv's interpreter, and every
later ``python3 -m ...`` call in the job names the same interpreter explicitly.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"

COMPANION_JOBS = ("companion-protected-main", "record-companion-release")
PINNED_DEPENDENCIES = ("jsonschema==4.26.0", "pyyaml==6.0.3")
COMPANION_MODULE = "scripts.companion_publication"

VENV_CREATION = re.compile(r"""(?<![\w/.-])python3?\s+-m\s+venv\s+(?P<path>\S+)""")

# A module invocation such as ``python3 -m pip`` or ``python3 -m scripts.x``.
# The interpreter token may be quoted, because a path under ``$RUNNER_TEMP``
# has to be quoted in shell.
_PYTHON_INVOCATION = re.compile(
    r"""(?P<interp>"[^"\n]*"|'[^'\n]*'|[^\s"'|;&()<>]+)\s+-m\s+(?P<module>pip3?|scripts(?:\.\w+)+)"""
)

# A ``pip`` executable invoked without ``-m`` (bare ``pip install`` also
# escapes the interpreter contract and installs outside the venv).
_BARE_PIP_EXECUTABLE = re.compile(r"""(?<![\w/.-])pip3?\s+(?:install|wheel)\b""")

FORBIDDEN_INSTALL_FLAGS = ("--break-system-packages", "--user")


def _step_run_texts(job: dict[str, Any]) -> list[tuple[int, str, str]]:
    """Return ``(index, name, run)`` for every step of ``job`` that has a shell body."""
    texts: list[tuple[int, str, str]] = []
    for index, step in enumerate(job["steps"]):
        run = step.get("run")
        if isinstance(run, str) and run.strip():
            texts.append((index, str(step.get("name", step.get("uses", ""))), run))
    return texts


def _created_venv_root(run: str) -> str | None:
    """Return the venv prefix created by ``run``, or None when it creates none."""
    match = VENV_CREATION.search(run)
    if match is None:
        return None
    return match.group("path").strip("\"'")


def _strip_quotes(token: str) -> str:
    return token.strip("\"'")


def _base_interpreter_violations(run: str, venv_root: str | None) -> list[str]:
    """Return violations of the explicit-venv-interpreter contract for ``run``.

    Preconditions: ``venv_root`` is the job-local venv prefix the job declared,
    or None when the job declared none.
    Postcondition: an empty list means every ``-m pip`` / ``-m scripts.*``
    invocation names the job's venv interpreter and no bare ``pip`` executable
    runs an install.
    """
    violations: list[str] = []
    expected_prefix = f"{venv_root.rstrip('/')}/bin/python" if venv_root else None

    for match in _PYTHON_INVOCATION.finditer(run):
        interpreter = _strip_quotes(match.group("interp"))
        module = match.group("module")
        if expected_prefix is not None and interpreter.startswith(expected_prefix):
            continue
        violations.append(
            f"{interpreter!r} runs -m {module} instead of the job-local venv interpreter"
        )

    # ``-m pip`` invocations are judged above; anything left that still runs a
    # ``pip`` executable directly bypasses the interpreter contract.
    residual = _PYTHON_INVOCATION.sub("", run)
    for match in _BARE_PIP_EXECUTABLE.finditer(residual):
        violations.append(
            f"bare pip executable {match.group(0)!r} bypasses the venv interpreter"
        )

    return violations


def _job_violations(job: dict[str, Any]) -> tuple[str | None, list[str]]:
    """Return the job's declared venv root plus every interpreter violation."""
    venv_roots: list[str] = []
    violations: list[str] = []
    for _index, _name, run in _step_run_texts(job):
        root = _created_venv_root(run)
        if root is not None:
            venv_roots.append(root)

    declared = venv_roots[0] if len(venv_roots) == 1 else None
    for index, name, run in _step_run_texts(job):
        for violation in _base_interpreter_violations(run, declared):
            violations.append(f"step {index} ({name}): {violation}")
    return declared, violations


def _load_release_workflow() -> dict[str, Any]:
    """Return the parsed release workflow."""
    workflow = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    if not isinstance(workflow, dict):
        raise ValueError(f"{RELEASE_WORKFLOW} is not a YAML mapping")
    return workflow


# --------------------------------------------------------------------------
# Inert base-interpreter protection: the guard itself must have teeth.
# --------------------------------------------------------------------------


def test_guard_rejects_a_bare_python3_pip_install_even_with_a_declared_venv() -> None:
    """A bare ``python3 -m pip`` is rejected even when the job declares a venv."""
    run = "python3 -m pip install jsonschema==4.26.0 pyyaml==6.0.3"

    violations = _base_interpreter_violations(run, ".companion-venv")

    assert violations, "the guard accepted a bare python3 -m pip install"


def test_guard_rejects_a_bare_python3_scripts_invocation() -> None:
    """A bare ``python3 -m scripts.*`` call is rejected."""
    run = "python3 -m scripts.companion_publication verify-bundle --bundle-dir dist/companion"

    assert _base_interpreter_violations(run, ".companion-venv")


def test_guard_rejects_absolute_base_interpreters_and_pip_executables() -> None:
    """Absolute system interpreters and a bare ``pip`` executable are rejected."""
    assert _base_interpreter_violations("/usr/bin/python3 -m pip install pyyaml", None)
    assert _base_interpreter_violations("pip install pyyaml", None)


def test_guard_rejects_every_invocation_when_the_job_declares_no_venv() -> None:
    """Without a declared venv no interpreter can satisfy the contract."""
    run = '"${RUNNER_TEMP}/companion-venv/bin/python" -m pip install pyyaml==6.0.3'

    assert _base_interpreter_violations(run, None)


def test_guard_accepts_and_venv_creation_is_detected() -> None:
    """The venv interpreter is accepted and the creation step is recognised."""
    run = (
        'python3 -m venv "${RUNNER_TEMP}/companion-venv"\n'
        '"${RUNNER_TEMP}/companion-venv/bin/python" -m pip install pyyaml==6.0.3\n'
        '"${RUNNER_TEMP}/companion-venv/bin/python" -m scripts.companion_publication build'
    )

    assert _created_venv_root(run) == "${RUNNER_TEMP}/companion-venv"
    assert _base_interpreter_violations(run, "${RUNNER_TEMP}/companion-venv") == []


# --------------------------------------------------------------------------
# Workflow graph: both companion jobs must route through one explicit venv.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_release_companion_job_provisions_exactly_one_job_local_venv(
    job_name: str,
) -> None:
    """Each companion job creates one venv and installs the same pins into it."""
    job = _load_release_workflow()["jobs"][job_name]
    creators = [
        (index, run)
        for index, _name, run in _step_run_texts(job)
        if _created_venv_root(run) is not None
    ]

    assert len(creators) == 1, f"{job_name} must create exactly one job-local venv"
    index, run = creators[0]
    venv_root = _created_venv_root(run)
    assert venv_root is not None
    pip_interpreters = [
        _strip_quotes(match.group("interp"))
        for match in _PYTHON_INVOCATION.finditer(run)
        if match.group("module").startswith("pip")
    ]
    assert pip_interpreters == [f"{venv_root}/bin/python"], (
        f"{job_name} must install its pins with the venv interpreter"
    )

    for dependency in PINNED_DEPENDENCIES:
        assert dependency in run, f"{job_name} lost the {dependency} pin"
    for flag in FORBIDDEN_INSTALL_FLAGS:
        assert flag not in run, f"{job_name} must not pass {flag}"
    assert "sudo" not in run

    later_python_steps = [
        step_index
        for step_index, _name, later in _step_run_texts(job)
        if step_index > index and " -m " in later
    ]
    assert later_python_steps, f"{job_name} has no python work after the venv step"


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_release_companion_job_routes_every_python_call_through_the_venv(
    job_name: str,
) -> None:
    """No step of a companion job may fall back to the base interpreter."""
    job = _load_release_workflow()["jobs"][job_name]

    venv_root, violations = _job_violations(job)

    assert venv_root is not None, f"{job_name} declares no job-local venv"
    assert violations == [], "\n".join(violations)


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_release_companion_job_keeps_companion_invocations_venv_routed(
    job_name: str,
) -> None:
    """The companion publication subcommands survive and run from the venv."""
    job = _load_release_workflow()["jobs"][job_name]
    venv_root, _violations = _job_violations(job)
    assert venv_root is not None

    invocations = [
        (index, _strip_quotes(match.group("interp")), match.group("module"))
        for index, _name, run in _step_run_texts(job)
        for match in _PYTHON_INVOCATION.finditer(run)
        if match.group("module") == COMPANION_MODULE
    ]

    assert invocations, f"{job_name} no longer invokes {COMPANION_MODULE}"
    for _index, interpreter, _module in invocations:
        assert interpreter.startswith(f"{venv_root}/bin/python"), (
            f"{job_name} invokes {COMPANION_MODULE} through {interpreter}"
        )

    companion_step_names = {
        str(step.get("name", ""))
        for step in job["steps"]
        if isinstance(step.get("run"), str) and COMPANION_MODULE in step["run"]
    }
    assert companion_step_names


def test_release_workflow_keeps_companion_publication_controls() -> None:
    """The venv switch leaves runners, permissions, attestation and uploads alone."""
    workflow = _load_release_workflow()
    jobs = workflow["jobs"]

    protected = jobs["companion-protected-main"]
    assert protected["runs-on"] == "${{ needs.pick-runner.outputs.runner }}"
    assert protected["needs"] == "pick-runner"
    assert protected["name"] == "Publish exact-commit companion artifact"
    assert protected["permissions"] == {
        "contents": "read",
        "id-token": "write",
        "attestations": "write",
    }
    protected_uses = [step.get("uses", "") for step in protected["steps"]]
    assert (
        "actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8"
        in protected_uses
    )
    assert (
        "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
        in protected_uses
    )

    acquisition = jobs["record-companion-release"]
    assert acquisition["runs-on"] == "${{ needs.pick-runner.outputs.runner }}"
    assert acquisition["needs"] == ["pick-runner", "build", "create-release"]
    assert acquisition["permissions"] == {
        "contents": "write",
        "id-token": "write",
        "attestations": "write",
    }
    acquisition_uses = [step.get("uses", "") for step in acquisition["steps"]]
    assert (
        "softprops/action-gh-release@efb35369e0ad2afab669f228072c1b0d510eae64"
        in acquisition_uses
    )

    assert "Publish verified release" in {
        str(step.get("name", "")) for step in acquisition["steps"]
    }
