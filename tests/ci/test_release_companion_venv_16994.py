"""Release companion jobs provision one job-temp venv, never the checkout (UD #16994).

``.github/workflows/release.yml`` ran ``python3 -m pip install`` in
``companion-protected-main`` and ``record-companion-release``. On the
Debian-family fleet runners the ``python3`` that resolves first is the
externally managed system interpreter, so PEP 668 rejects the install and both
jobs die before any companion bundle is built, verified or acquired — which is
what keeps the main-branch release workflow red.

The contract pinned here is the repository's approved job-local virtualenv
pattern (``ci-standard.yml``): one venv per run, the same pins installed with
that venv's interpreter, and every later module invocation naming that same
interpreter. The venv location is pinned once, under the runner's job-temp
directory and outside the checkout: ``scripts.companion_publication`` refuses
a dirty tree, so an in-checkout venv merely moves the failure from the install
step (PEP 668, exit 1) to the build step (clean-tree refusal, exit 2).
"""

from __future__ import annotations

import posixpath
import re
import shutil
import subprocess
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

# The venv location is defined once, as a pick-runner job output, and every
# companion step references it through that output so no step can carry a
# divergent (or in-tree) spelling.
VENV_OUTPUT = "companion_venv"
VENV_EXPR = re.compile(
    r"""\$\{\{\s*needs\.pick-runner\.outputs\.companion_venv\s*\}\}"""
)
# The emitted value stays unexpanded shell text; each consuming job resolves
# ``${RUNNER_TEMP}`` on its own runner.
_PICKER_EMIT = re.compile(
    r"""echo\s+'companion_venv=(?P<value>[^']*)'\s*>>\s*"\$GITHUB_OUTPUT\""""
)
RUNNER_TEMP_PREFIX = "${RUNNER_TEMP}/"
WORKSPACE_DIR = "${{ github.workspace }}"

# Actions contract: RUNNER_TEMP is the job's temporary directory, a sibling of
# the per-repository workspace. These sample values reproduce that layout so
# the pin can be resolved and compared without a live runner.
SAMPLE_WORKSPACE = "/home/runner/_work/UpstreamDrift/UpstreamDrift"
SAMPLE_RUNNER_TEMP = "/home/runner/_work/_temp"

# Companion subcommands per job, split by lifecycle phase: bootstrap installs
# with pip, verify and readback must all share the one venv interpreter.
PHASE_SUBCOMMANDS = {
    "companion-protected-main": frozenset({"build", "verify-bundle", "record-actions"}),
    "record-companion-release": frozenset(
        {"record-release", "verify-release-download"}
    ),
}

VENV_CREATION = re.compile(r"""(?<![\w/.-])python3?\s+-m\s+venv\s+(?P<path>\S+)""")

# A module invocation such as ``python3 -m pip`` or ``python3 -m scripts.x``.
# The interpreter token may be quoted, because a path under ``$RUNNER_TEMP``
# has to be quoted in shell.
_PYTHON_INVOCATION = re.compile(
    r"""(?P<interp>"[^"\n]*"|'[^'\n]*'|[^\s"'|;&()<>]+)\s+-m\s+(?P<module>pip3?|scripts(?:\.\w+)+)"""
)

# The subcommand token that follows ``-m scripts.companion_publication``.
_COMPANION_SUBCOMMAND = re.compile(r"""\s+(?P<command>[a-z][a-z-]+)""")

# A ``pip`` executable invoked without ``-m`` (bare ``pip install`` also
# escapes the interpreter contract and installs outside the venv).
_BARE_PIP_EXECUTABLE = re.compile(r"""(?<![\w/.-])pip3?\s+(?:install|wheel)\b""")

FORBIDDEN_INSTALL_FLAGS = ("--break-system-packages", "--user")


def _load_release_workflow() -> dict[str, Any]:
    """Return the parsed release workflow."""
    workflow = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    if not isinstance(workflow, dict):
        raise ValueError(f"{RELEASE_WORKFLOW} is not a YAML mapping")
    return workflow


def _venv_location(workflow: dict[str, Any]) -> str:
    """Return the single venv location the workflow pins, in runner-temp form.

    Postcondition: the value starts with ``${RUNNER_TEMP}/``; it raises
    (fails loudly) when the workflow defines no such single pin.
    """
    picker = workflow["jobs"]["pick-runner"]
    outputs = picker.get("outputs") or {}
    assert VENV_OUTPUT in outputs, (
        "pick-runner must define the one companion_venv location output"
    )
    assert outputs[VENV_OUTPUT] == f"${{{{ steps.check.outputs.{VENV_OUTPUT} }}}}", (
        f"pick-runner output {VENV_OUTPUT!r} must mirror the check step"
    )
    runs = [
        str(step.get("run", ""))
        for step in picker["steps"]
        if step.get("id") == "check"
    ]
    assert len(runs) == 1, "pick-runner needs exactly one step with id 'check'"
    match = _PICKER_EMIT.search(runs[0])
    assert match is not None, "the pick-runner check step must emit the venv location"
    location = match.group("value")
    assert location.startswith(RUNNER_TEMP_PREFIX), (
        f"the pinned venv location {location!r} is not under the runner job-temp "
        "directory, so it can land inside the checkout"
    )
    assert WORKSPACE_DIR not in location, (
        f"the pinned venv location {location!r} references the checkout"
    )
    return location


def _assert_resolves_outside_checkout(location: str) -> None:
    """Fail loudly unless ``location`` resolves outside the workspace layout."""
    assert WORKSPACE_DIR not in location
    if not location.startswith(RUNNER_TEMP_PREFIX):
        raise AssertionError(
            f"venv location {location!r} is not pinned to ${{RUNNER_TEMP}}, so a "
            "temporary-directory default that varies by runner could place it "
            "inside the checkout"
        )
    resolved = posixpath.normpath(
        SAMPLE_RUNNER_TEMP + location[len(RUNNER_TEMP_PREFIX) :]
    )
    workspace = posixpath.normpath(SAMPLE_WORKSPACE)
    if resolved == workspace or resolved.startswith(workspace + "/"):
        raise AssertionError(
            f"venv location {location!r} resolves to {resolved!r}, inside the "
            f"checkout {workspace!r}"
        )


def _expand(text: str, location: str) -> str:
    """Substitute the pinned venv location into ``needs``-expression references."""
    return VENV_EXPR.sub(lambda _match: location, text)


def _raw_step_texts(job: dict[str, Any]) -> list[tuple[int, str, str]]:
    """Return ``(index, name, run)`` for every step of ``job`` with a shell body."""
    texts: list[tuple[int, str, str]] = []
    for index, step in enumerate(job["steps"]):
        run = step.get("run")
        if isinstance(run, str) and run.strip():
            texts.append((index, str(step.get("name", step.get("uses", ""))), run))
    return texts


def _step_run_texts(job: dict[str, Any], location: str) -> list[tuple[int, str, str]]:
    """Return ``(index, name, run)`` with the pinned venv location expanded."""
    return [
        (index, name, _expand(run, location))
        for index, name, run in _raw_step_texts(job)
    ]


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


def _job_violations(job: dict[str, Any], location: str) -> tuple[str | None, list[str]]:
    """Return the job's declared venv root plus every interpreter violation."""
    venv_roots: list[str] = []
    violations: list[str] = []
    for _index, _name, run in _step_run_texts(job, location):
        root = _created_venv_root(run)
        if root is not None:
            venv_roots.append(root)

    declared = venv_roots[0] if len(venv_roots) == 1 else None
    for index, name, run in _step_run_texts(job, location):
        for violation in _base_interpreter_violations(run, declared):
            violations.append(f"step {index} ({name}): {violation}")
    return declared, violations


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
# Location contract: one named path, defined once, resolved outside the tree.
# --------------------------------------------------------------------------


def test_venv_location_is_defined_once_and_outside_the_checkout() -> None:
    """The whole workflow spells the venv location exactly once, under $RUNNER_TEMP."""
    workflow = _load_release_workflow()
    location = _venv_location(workflow)
    _assert_resolves_outside_checkout(location)

    literals = 0
    for job in workflow["jobs"].values():
        for _index, _name, run in _raw_step_texts(job):
            literals += run.count(location)
    assert literals == 1, (
        f"the venv location {location!r} is spelled {literals} times in step bodies; "
        "it must be defined once and referenced through the pick-runner output"
    )
    assert "companion-publication-venv" not in yaml.safe_dump(
        {
            name: job.get("env")
            for name, job in workflow["jobs"].items()
            if isinstance(job, dict)
        }
    ), "no job env may re-derive the venv location"


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_companion_job_venv_resolves_outside_the_checkout(job_name: str) -> None:
    """Every job that needs a venv creates exactly the pinned out-of-tree one."""
    workflow = _load_release_workflow()
    location = _venv_location(workflow)
    job = workflow["jobs"][job_name]

    creators = [
        _created_venv_root(run)
        for _index, _name, run in _step_run_texts(job, location)
        if _created_venv_root(run) is not None
    ]
    assert creators == [location], (
        f"{job_name} must create exactly one venv at the pinned location, got {creators}"
    )
    assert job["defaults"]["run"]["working-directory"] == WORKSPACE_DIR, (
        f"{job_name} must keep the workspace as the build working directory"
    )


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_companion_job_refuses_a_dirtied_checkout_before_publication(
    job_name: str,
) -> None:
    """A runtime guard makes an untracked file under the checkout fail the job."""
    workflow = _load_release_workflow()
    location = _venv_location(workflow)
    steps = _step_run_texts(workflow["jobs"][job_name], location)
    create_index = next(
        index for index, _name, run in steps if _created_venv_root(run) is not None
    )
    companion_index = next(
        index for index, _name, run in steps if COMPANION_MODULE in run
    )

    guards = [
        (index, run)
        for index, _name, run in steps
        if create_index < index < companion_index
        and "git status --porcelain" in run
        and "--untracked-files=all" in run
    ]
    assert guards, (
        f"{job_name} must fail fast between venv provisioning and publication "
        "when the checkout gained any untracked file"
    )
    guard_run = guards[0][1]
    assert "exit 1" in guard_run, f"{job_name} dirtied-checkout guard must fail loudly"


# --------------------------------------------------------------------------
# The clean-tree gate itself: proven live so the workflow cannot rot into a
# configuration that the publication build would refuse.
# --------------------------------------------------------------------------


def test_publication_gate_refuses_a_dirty_worktree(tmp_path: Path) -> None:
    """An in-checkout venv dirties the tree and the build gate refuses it.

    The same environment moved outside the tree passes the clean check, so the
    refusal is caused by the location — exactly the #16994 regression this
    module must never allow back into the workflow.
    """
    if shutil.which("git") is None:
        pytest.skip("git is required to exercise the clean-tree gate")
    pytest.importorskip("jsonschema")
    from scripts import companion_catalog

    repo = tmp_path / "repo"
    repo.mkdir()

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
        )

    _git("init", "-q")
    _git("config", "user.email", "gate-test@example.invalid")
    _git("config", "user.name", "gate test")
    _git("commit", "-q", "--allow-empty", "-m", "seed")

    in_tree = repo / ".companion-publication-venv"
    (in_tree / "bin").mkdir(parents=True)
    (in_tree / "bin" / "python").write_text("# stub\n", encoding="utf-8")
    with pytest.raises(companion_catalog.CatalogAuthorityError, match="clean tree"):
        companion_catalog.build_payload_set(repo, require_clean=True)

    in_tree.rename(tmp_path / "companion-publication-venv")
    with pytest.raises(companion_catalog.CatalogAuthorityError) as excinfo:
        companion_catalog.build_payload_set(repo, require_clean=True)
    assert "clean tree" not in str(excinfo.value), (
        f"an out-of-tree environment still dirties the checkout: {excinfo.value}"
    )


# --------------------------------------------------------------------------
# Workflow graph: both companion jobs must route through one explicit venv.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_release_companion_job_provisions_exactly_one_job_local_venv(
    job_name: str,
) -> None:
    """Each companion job creates one venv and installs the same pins into it."""
    workflow = _load_release_workflow()
    location = _venv_location(workflow)
    job = workflow["jobs"][job_name]
    creators = [
        (index, run)
        for index, _name, run in _step_run_texts(job, location)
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
        for step_index, _name, later in _step_run_texts(job, location)
        if step_index > index and " -m " in later
    ]
    assert later_python_steps, f"{job_name} has no python work after the venv step"


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_release_companion_job_routes_every_python_call_through_the_venv(
    job_name: str,
) -> None:
    """No step of a companion job may fall back to the base interpreter."""
    workflow = _load_release_workflow()
    location = _venv_location(workflow)
    job = workflow["jobs"][job_name]

    venv_root, violations = _job_violations(job, location)

    assert venv_root is not None, f"{job_name} declares no job-local venv"
    assert violations == [], "\n".join(violations)


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_release_companion_job_keeps_companion_invocations_venv_routed(
    job_name: str,
) -> None:
    """The companion publication subcommands survive and run from the venv."""
    workflow = _load_release_workflow()
    location = _venv_location(workflow)
    job = workflow["jobs"][job_name]
    venv_root, _violations = _job_violations(job, location)
    assert venv_root is not None

    invocations = [
        (index, _strip_quotes(match.group("interp")), match.group("module"))
        for index, _name, run in _step_run_texts(job, location)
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


@pytest.mark.parametrize("job_name", COMPANION_JOBS)
def test_one_interpreter_serves_bootstrap_verify_and_readback(job_name: str) -> None:
    """Bootstrap, verify and readback share exactly one interpreter, no second python.

    Postcondition: every module invocation token in the job equals the pinned
    venv interpreter, and the job covers exactly its declared lifecycle phases.
    """
    workflow = _load_release_workflow()
    location = _venv_location(workflow)
    venv_python = f"{location}/bin/python"
    job = workflow["jobs"][job_name]

    interpreters: set[str] = set()
    subcommands: set[str] = set()
    for _index, _name, run in _step_run_texts(job, location):
        for match in _PYTHON_INVOCATION.finditer(run):
            interpreters.add(_strip_quotes(match.group("interp")))
            if match.group("module") != COMPANION_MODULE:
                continue
            following = _COMPANION_SUBCOMMAND.match(run, match.end())
            assert following is not None, (
                f"{job_name} invokes {COMPANION_MODULE} without a subcommand"
            )
            subcommands.add(following.group("command"))

    assert interpreters == {venv_python}, (
        f"{job_name} runs module work through {sorted(interpreters)}; "
        f"only the pinned venv interpreter {venv_python!r} may run python"
    )
    assert frozenset(subcommands) == PHASE_SUBCOMMANDS[job_name], (
        f"{job_name} phases changed: {sorted(subcommands)}"
    )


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
