"""Contract for the Windows x64 ``upstream_physics`` release wheel (#18565)."""

from __future__ import annotations

import fnmatch
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

yaml = pytest.importorskip("yaml")
pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
WHEEL_WORKFLOW = WORKFLOWS / "kernel-wheel.yml"
RELEASE_WORKFLOW = WORKFLOWS / "release.yml"
_SHA_PIN = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


def _load(path: Path) -> dict[str, Any]:
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    # PyYAML reads the bare ``on`` key as the boolean True.
    workflow["on"] = workflow.pop(True, workflow.get("on"))
    return workflow


def _script(job: dict[str, Any]) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_actions_are_sha_pinned() -> None:
    for path in (WHEEL_WORKFLOW, RELEASE_WORKFLOW):
        for job in _load(path)["jobs"].values():
            for step in job.get("steps", []):
                if "uses" in step:
                    assert _SHA_PIN.match(step["uses"]), (path.name, step["uses"])


@pytest.mark.parametrize(
    "changed",
    [
        "rust_core/upstream-physics/src/lib.rs",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "pyproject.toml",
        "src/shared/python/physics/rust_kernel.py",
        "scripts/release/verify_kernel_wheel.py",
        ".github/workflows/kernel-wheel.yml",
        ".github/workflows/release.yml",
    ],
)
def test_pull_requests_touching_wheel_inputs_run_the_build(changed: str) -> None:
    patterns = _load(WHEEL_WORKFLOW)["on"]["pull_request"]["paths"]

    assert any(fnmatch.fnmatch(changed, pattern) for pattern in patterns)


def test_no_nightly_schedule_or_os_matrix() -> None:
    workflow = _load(WHEEL_WORKFLOW)

    assert set(workflow["on"]) == {"workflow_call", "pull_request"}
    for job in workflow["jobs"].values():
        assert "matrix.os" not in job["runs-on"]
        assert '["windows-latest"]' in job["runs-on"]
        assert "CI_RUNNER_MODE" in job["runs-on"]
        assert "head.repo.full_name == github.repository" in job["if"]


def test_build_uses_the_committed_lock() -> None:
    assert (REPO_ROOT / "Cargo.lock").is_file()
    ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "Cargo.lock" not in ignored
    build = _script(_load(WHEEL_WORKFLOW)["jobs"]["build"])
    assert "maturin build --release --locked" in build
    assert "cp310-abi3-win_amd64" in build


def test_crate_builds_a_single_stable_abi_wheel() -> None:
    manifest = REPO_ROOT / "rust_core" / "upstream-physics" / "Cargo.toml"

    assert "pyo3/abi3-py310" in manifest.read_text(encoding="utf-8")


def test_exact_wheel_is_tested_without_rust_on_each_python() -> None:
    job = _load(WHEEL_WORKFLOW)["jobs"]["verify"]
    script = _script(job)

    assert job["needs"] == "build"
    assert job["strategy"]["matrix"]["python"] == ["3.10", "3.11", "3.13"]
    assert "sha256" in script.lower()
    assert "--only-binary=:all:" in script
    assert "--require-no-rust" in script
    assert "maturin" not in script


def test_pull_request_runs_publish_nothing() -> None:
    workflow = _load(WHEEL_WORKFLOW)

    assert workflow["permissions"] == {"contents": "read"}
    text = WHEEL_WORKFLOW.read_text(encoding="utf-8")
    assert "action-gh-release" not in text
    assert "pypi-publish" not in text


def test_release_publishes_only_a_verified_attested_wheel() -> None:
    jobs = _load(RELEASE_WORKFLOW)["jobs"]

    assert jobs["kernel-wheel"]["uses"] == "./.github/workflows/kernel-wheel.yml"
    assert "refs/tags/v" in jobs["kernel-wheel"]["if"]
    assert "kernel-wheel" in jobs["publish-pypi"]["needs"]
    assert "attest-kernel-wheel" in jobs["create-release"]["needs"]
    assert jobs["attest-kernel-wheel"]["needs"] == ["pick-runner", "kernel-wheel"]
    release = next(
        step
        for step in jobs["create-release"]["steps"]
        if step.get("id") == "github-release"
    )
    assert "kernel-dist/*" in release["with"]["files"].split()


def test_carry_check_rejects_out_of_tolerance_results() -> None:
    from scripts.release.verify_kernel_wheel import check_carry

    check_carry(200.0 * (1 + 5e-7), 200.0)
    for bad in (200.01, math.nan):
        with pytest.raises(ValueError, match="carry"):
            check_carry(bad, 200.0)


def test_rust_toolchain_on_path_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.release import verify_kernel_wheel

    monkeypatch.setattr(verify_kernel_wheel.shutil, "which", lambda name: f"/x/{name}")
    with pytest.raises(RuntimeError, match="cargo"):
        verify_kernel_wheel.require_no_rust_toolchain()


def test_reference_carry_is_pinned_to_the_required_revision() -> None:
    from scripts.release.verify_kernel_wheel import REFERENCE

    source = (REPO_ROOT / "src/shared/python/physics/rust_kernel.py").read_text(
        encoding="utf-8"
    )
    required = int(re.search(r"^MIN_PHYSICS_REVISION = (\d+)", source, re.MULTILINE)[1])

    assert (
        json.loads(REFERENCE.read_text(encoding="utf-8"))["physics_revision"]
        == required
    )


def test_windows_jobs_check_out_only_what_they_need() -> None:
    """The full tree has paths beyond Windows MAX_PATH."""
    for job in _load(WHEEL_WORKFLOW)["jobs"].values():
        checkout = next(
            index
            for index, step in enumerate(job["steps"])
            if step.get("uses", "").startswith("actions/checkout@")
        )
        assert "core.longpaths true" in job["steps"][checkout - 1]["run"]
        assert job["steps"][checkout]["with"]["sparse-checkout"].split()


def test_committed_lock_passes_the_root_clutter_guard() -> None:
    source = REPO_ROOT / "scripts" / "check_root_clutter.py"

    assert '"Cargo.lock"' in source.read_text(encoding="utf-8")


def test_committed_lock_is_an_allowed_root_entry() -> None:
    allowlist = REPO_ROOT / "scripts" / "config" / "root_allowlist.json"

    assert '"Cargo.lock"' in allowlist.read_text(encoding="utf-8")
