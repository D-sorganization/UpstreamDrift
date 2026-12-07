"""The unit-test gate installs the upstream-physics Rust kernel (#9411) built once (#16369).

``ball_simulator`` enforces strict Rust parity and raises when the kernel is
missing, so a unit gate without the wheel fails every BunkerShot workbench/GUI
test on Linux. These checks pin two things:

1. the kernel really lands in the unit-gate venv and is probed fail-closed
   before pytest runs (#9411), and
2. exactly **one** job compiles it. The gate is a shard matrix, and while every
   leg carried its own ``maturin build --release`` the same bytes were
   recompiled three times per run inside the legs' setup budget (#16369).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"

BUILDER_JOB = "unit-gate-rust-wheel"
LEG_JOB = "unit-test-gate"
RUN_STEP = "Run Green-Suite Unit Gate"
PREPARE_STEP = "Install Unit Gate Python"
BUILD_STEP = "Build upstream-physics Rust wheel"
UPLOAD_STEP = "Upload upstream-physics Rust wheel"
DOWNLOAD_STEP = "Download upstream-physics Rust wheel"
INSTALL_STEP = "Install upstream-physics Rust kernel"
ARTIFACT = "unit-gate-upstream-physics-wheel"
WHEEL_OUT_DIR = "unit-gate-wheels"
WHEEL_DIR_EXPR = "${{ runner.temp }}/unit-gate-wheels/"
CRATE_PATH = "rust_core/upstream-physics"
CRATE_MANIFEST = f"{CRATE_PATH}/Cargo.toml"
WHEEL_GLOB = "upstream_physics-*.whl"
IMPORT_PROBE = "scripts/ci/import_built_rust_wheels.py upstream_physics"
UNIT_GATE_VENV = '"$RUNNER_TEMP/unit-gate-venv/bin/python"'
RUST_TOOLCHAIN_ACTION = "dtolnay/rust-toolchain@"
LEG_ONLY_SETUP_STEPS = (
    "Install Rust toolchain",
    "Verify Rust toolchain",
    "Cache Cargo registry",
    "Prepare job-owned Rust environment",
    "Bootstrap rustup without editing shell profiles",
    "Build and install upstream-physics Rust kernel",
)


def _workflow() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _job(job_id: str) -> dict[str, Any]:
    return _workflow()["jobs"][job_id]


def _step_names(job: dict[str, Any]) -> list[str]:
    return [step.get("name", "") for step in job["steps"]]


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return job["steps"][_step_names(job).index(name)]


def _maturin_builds(job: dict[str, Any]) -> int:
    """Count maturin builds of the physics crate in one job."""
    return sum(str(step.get("run", "")).count(CRATE_MANIFEST) for step in job["steps"])


def _python_version(job: dict[str, Any]) -> object:
    setup = next(
        step
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    )
    return setup["with"]["python-version"]


def _runner_expression(job: dict[str, Any]) -> str:
    return " ".join(str(job["runs-on"]).split())


@pytest.mark.unit
def test_legs_no_longer_compile_the_kernel_themselves() -> None:
    """Each shard leg consumes the shared wheel instead of rebuilding it.

    Load-bearing: this is the regression guard for #16369. Reinstating the
    per-leg ``maturin build`` (the shape this file used to pin) makes the crate
    path reappear in the legs and fails here.
    """
    job = _job(LEG_JOB)
    names = _step_names(job)
    assert CRATE_PATH not in str(job["steps"]), "a leg still builds the kernel"
    assert "maturin" not in str(job["steps"])
    assert RUST_TOOLCHAIN_ACTION not in str(job["steps"])
    for retired in LEG_ONLY_SETUP_STEPS:
        assert retired not in names
    assert "CARGO_NET_GIT_FETCH_WITH_CLI" not in (job.get("env") or {})


@pytest.mark.unit
def test_builder_compiles_the_kernel_once_with_the_parity_invocation() -> None:
    builder = _job(BUILDER_JOB)
    assert _maturin_builds(builder) == 1, "exactly one maturin build feeds the gate"

    run = _step(builder, BUILD_STEP)["run"]
    assert UNIT_GATE_VENV not in run, "the builder owns no unit-gate venv"
    assert "--interpreter python" in run
    assert "--features python --release" in run
    assert f'--out "$RUNNER_TEMP/{WHEEL_OUT_DIR}"' in run
    assert "|| true" not in run


@pytest.mark.unit
def test_builder_and_legs_resolve_to_the_same_runner_and_python() -> None:
    """A cp311 manylinux wheel is only installable where it was compiled.

    ``pip`` rejects a mismatched interpreter tag and a glibc tag from another
    runner class, so the builder must follow the same dispatcher expression and
    the same interpreter as the legs that install its output.
    """
    builder = _job(BUILDER_JOB)
    legs = _job(LEG_JOB)

    assert _runner_expression(builder) == _runner_expression(legs)
    assert _python_version(builder) == _python_version(legs) == "3.11"


@pytest.mark.unit
def test_legs_depend_on_the_builder_which_gates_the_merge() -> None:
    legs = _job(LEG_JOB)
    builder = _job(BUILDER_JOB)
    assert BUILDER_JOB in legs["needs"]
    assert set(builder["needs"]) == {"pick-runner", "changed-paths"}
    assert builder["if"] == legs["if"], (
        "a builder that runs when the legs do not (or the reverse) is a false red"
    )

    gate = _job("quality-gate")
    assert BUILDER_JOB in gate["needs"], "#13364: a gating job outside the aggregate"
    aggregate = _step(gate, "Aggregate quality gate results")
    assert aggregate["env"]["UNIT_GATE_RUST_WHEEL"] == (
        f"${{{{ needs.{BUILDER_JOB}.result }}}}"
    )
    assert "unit-gate-rust-wheel:$UNIT_GATE_RUST_WHEEL" in aggregate["run"]


@pytest.mark.unit
def test_builder_publishes_the_wheel_and_fails_closed_when_it_is_missing() -> None:
    builder = _job(BUILDER_JOB)
    upload = _step(builder, UPLOAD_STEP)
    assert upload["with"]["name"] == ARTIFACT
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["path"] == WHEEL_DIR_EXPR
    assert upload["with"]["retention-days"] == 1
    assert _step_names(builder)[-1] == UPLOAD_STEP, (
        "the wheel is the builder's last word: nothing may run after the upload "
        "and leave the artifact unpublished on failure"
    )


@pytest.mark.unit
def test_leg_installs_the_downloaded_kernel_and_probes_before_pytest() -> None:
    job = _job(LEG_JOB)
    names = _step_names(job)
    assert INSTALL_STEP in names, (
        "unit-test-gate must install the upstream-physics wheel"
    )
    install = names.index(INSTALL_STEP)
    assert names.index("Install Unit Test Dependencies") < install
    assert names.index(DOWNLOAD_STEP) < install
    assert install < names.index(RUN_STEP)

    download = _step(job, DOWNLOAD_STEP)
    assert download["with"]["name"] == ARTIFACT
    assert download["with"]["path"] == WHEEL_DIR_EXPR

    run = _step(job, INSTALL_STEP)["run"]
    assert UNIT_GATE_VENV in run
    assert "--force-reinstall --no-deps" in run
    assert WHEEL_GLOB in run
    assert IMPORT_PROBE in run
    assert "|| true" not in run


@pytest.mark.unit
def test_builder_prepares_fresh_rust_homes_before_the_toolchain() -> None:
    builder = _job(BUILDER_JOB)
    assert _uses_fresh_rust_homes(builder)
    names = _step_names(builder)
    assert names.index(PREPARE_STEP) < names.index("Prepare job-owned Rust environment")
    assert names.index("Prepare job-owned Rust environment") < names.index(
        "Install Rust toolchain"
    )
    assert names.index("Verify Rust toolchain") < names.index(BUILD_STEP)
    assert "|| rm -f Cargo.lock" in _step(builder, BUILD_STEP)["run"], (
        "cargo leaves an untracked Cargo.lock that trips the root-clutter gate "
        "in a later job on the same reused workspace"
    )


def _uses_fresh_rust_homes(job: dict[str, Any]) -> bool:
    """Recognize the tested preparation command only before toolchain setup."""
    env = job.get("env") or {}
    if "RUSTUP_HOME" in env or "CARGO_HOME" in env:
        return False
    for step in job.get("steps") or []:
        if str(step.get("uses", "")).startswith(RUST_TOOLCHAIN_ACTION):
            return False
        if step.get("run") == "python scripts/ci/prepare_rust_environment.py":
            return not any(
                name in (step.get("env") or {})
                for name in ("RUNNER_TEMP", "GITHUB_ENV", "RUSTUP_HOME", "CARGO_HOME")
            )
    return False


@pytest.mark.unit
@pytest.mark.parametrize("mutation", ["late", "wrong-command", "override", "missing"])
def test_fresh_rust_preparation_cannot_bypass_isolation_contract(mutation: str) -> None:
    job = _job(BUILDER_JOB)
    steps = job["steps"]
    prepare = steps.pop(_step_names(job).index("Prepare job-owned Rust environment"))
    if mutation == "late":
        steps.append(prepare)
    elif mutation == "wrong-command":
        prepare["run"] = "echo prepared"
        steps.insert(0, prepare)
    elif mutation == "override":
        prepare["env"] = {"RUNNER_TEMP": "shared-state"}
        steps.insert(0, prepare)
    assert not _uses_fresh_rust_homes(job)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mutation", "probe"),
    [
        ("per_leg_build", "legs_build"),
        ("drop_needs", "needs_edge"),
        ("wrong_python", "python_tag"),
        ("warn_on_missing", "upload_guard"),
        ("no_probe", "import_probe"),
    ],
)
def test_build_once_contract_rejects_each_regression(mutation: str, probe: str) -> None:
    """Every mutation is a regression a reviewer must not be able to ship."""
    builder = _job(BUILDER_JOB)
    legs = _job(LEG_JOB)
    if mutation == "per_leg_build":
        legs["steps"].append(
            {
                "name": "Legacy per-leg build",
                "run": f"maturin build -m {CRATE_MANIFEST}",
            }
        )
        observed = _maturin_builds(legs) > 0
    elif mutation == "drop_needs":
        legs["needs"] = [n for n in legs["needs"] if n != BUILDER_JOB]
        observed = BUILDER_JOB not in legs["needs"]
    elif mutation == "wrong_python":
        _step(builder, PREPARE_STEP)["with"]["python-version"] = "3.12"
        observed = _python_version(builder) != _python_version(_job(LEG_JOB))
    elif mutation == "warn_on_missing":
        _step(builder, UPLOAD_STEP)["with"]["if-no-files-found"] = "warn"
        observed = _step(builder, UPLOAD_STEP)["with"]["if-no-files-found"] != "error"
    else:
        legs["steps"] = [
            {**s, "run": s.get("run", "").replace(IMPORT_PROBE, "echo skipped")}
            if s.get("name") == INSTALL_STEP
            else s
            for s in legs["steps"]
        ]
        observed = IMPORT_PROBE not in _step(legs, INSTALL_STEP)["run"]
    assert observed, f"the {probe} contract does not notice the {mutation} mutation"


ISOLATED_RUSTUP_HOME = "${{ github.workspace }}/.rustup-home"


def _rust_toolchain_jobs() -> list[tuple[str, str, dict[str, Any]]]:
    found: list[tuple[str, str, dict[str, Any]]] = []
    for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        workflow = _workflow_at(path) or {}
        for job_id, job in (workflow.get("jobs") or {}).items():
            steps = job.get("steps") or []
            if any(
                str(s.get("uses", "")).startswith(RUST_TOOLCHAIN_ACTION) for s in steps
            ):
                found.append((path.name, job_id, job))
    return found


def _workflow_at(path: Path) -> dict[str, Any] | None:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.unit
def test_every_rust_toolchain_job_uses_an_isolated_rustup_home() -> None:
    """A shared ~/.rustup lets the image's preinstalled toolchain break installs.

    rustup upgrading the runner image's partially recorded ``stable`` in place
    aborts with ``detected conflict: 'bin/cargo'`` before any test runs
    (#11595). Accept workspace isolation or the tested fresh runtime
    preparation (#11977); job-level env cannot use the runner context.
    """
    jobs = _rust_toolchain_jobs()
    assert jobs, "expected at least one job that installs Rust"
    offenders = [
        f"{workflow}:{job_id}"
        for workflow, job_id, job in jobs
        if (job.get("env") or {}).get("RUSTUP_HOME") != ISOLATED_RUSTUP_HOME
        and not _uses_fresh_rust_homes(job)
    ]
    assert not offenders, (
        f"jobs without RUSTUP_HOME={ISOLATED_RUSTUP_HOME}: {offenders}"
    )


ISOLATED_CARGO_HOME = "${{ github.workspace }}/.cargo-home"

# Jobs that deliberately deviate from the shared CARGO_HOME convention. Each is
# a known, separate gap (see the reason); an entry here must be removed as soon
# as the job conforms, which test_cargo_home_exemptions_are_still_needed enforces.
CARGO_HOME_EXEMPT_JOBS = {
    ("tauri-build.yml", "check"): "uses its own .cargo-tauri-check directory",
    (
        "tauri-build.yml",
        "build",
    ): "matrix job whose Windows leg installs rustup under %USERPROFILE%",
}


def _cargo_home(job: dict[str, Any]) -> object:
    return (job.get("env") or {}).get("CARGO_HOME")


@pytest.mark.unit
def test_every_rust_toolchain_job_uses_an_isolated_cargo_home() -> None:
    """Concurrent jobs sharing ~/.cargo can delete binaries from one another.

    Every Rust job must isolate both homes through workspace bindings
    (RM#2021) or tested fresh runtime preparation (#11977).
    """
    jobs = _rust_toolchain_jobs()
    assert jobs, "expected at least one job that installs Rust"
    offenders = [
        f"{workflow}:{job_id}"
        for workflow, job_id, job in jobs
        if (workflow, job_id) not in CARGO_HOME_EXEMPT_JOBS
        and not _uses_fresh_rust_homes(job)
        and (
            _cargo_home(job) != ISOLATED_CARGO_HOME
            or (job.get("env") or {}).get("RUSTUP_HOME") != ISOLATED_RUSTUP_HOME
        )
    ]
    assert not offenders, (
        f"jobs without RUSTUP_HOME={ISOLATED_RUSTUP_HOME} and "
        f"CARGO_HOME={ISOLATED_CARGO_HOME}: {offenders}"
    )


@pytest.mark.unit
def test_cargo_home_exemptions_are_still_needed() -> None:
    by_key = {(w, j): job for w, j, job in _rust_toolchain_jobs()}
    stale = [
        f"{w}:{j}"
        for (w, j) in CARGO_HOME_EXEMPT_JOBS
        if (w, j) not in by_key or _cargo_home(by_key[(w, j)]) == ISOLATED_CARGO_HOME
    ]
    assert not stale, f"remove stale CARGO_HOME exemptions: {stale}"


@pytest.mark.unit
def test_no_rust_job_caches_the_shared_home_cargo() -> None:
    """Cache paths must follow CARGO_HOME, not the shared ~/.cargo."""
    offenders = [
        f"{workflow}:{job_id}"
        for workflow, job_id, job in _rust_toolchain_jobs()
        if (workflow, job_id) not in CARGO_HOME_EXEMPT_JOBS
        and "~/.cargo" in str(job.get("steps"))
    ]
    assert not offenders, f"jobs still referencing ~/.cargo: {offenders}"
