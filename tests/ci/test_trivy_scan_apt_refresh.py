"""The Trivy gate must scan an apt layer that re-resolved from Debian's feed.

Run 48350858903 on PR #16438 failed the blocking table scan with fixed
packages: ``libc6``/``libc-bin`` ``2.41-12+deb13u5`` (fixed ``...u6``) and
``libdbus-1-3`` ``1.16.2-2`` (fixed ``1.16.6-0+deb13u1``).  The runtime stage
already installs and then upgrades from Debian's feed (install first so
transitive fixes land; upgrade last, #16437), but BuildKit reused the
cached layer because neither the pinned base digest nor the instruction text
had changed since the Debian point/security upload.  Refreshing the digest is
not possible while the upstream tag is unchanged, so the scan workflow threads
a per-run token into the Dockerfile: changing the token changes the layer's
cache key and forces apt to re-resolve the current suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "Dockerfile"
WORKFLOW = ROOT / ".github" / "workflows" / "docker-security-scan.yml"
APT_UPGRADE = "apt-get upgrade -y"


def _instructions(text: str) -> list[str]:
    """Join Dockerfile continuations so each instruction is one string."""
    instructions: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.rstrip()
        if not stripped or stripped.lstrip().startswith("#"):
            if current:
                instructions.append("\n".join(current))
                current = []
            continue
        current.append(stripped)
        if not stripped.endswith("\\"):
            instructions.append("\n".join(current))
            current = []
    if current:
        instructions.append("\n".join(current))
    return instructions


def test_runtime_apt_layer_is_keyed_by_a_refresh_token() -> None:
    instructions = _instructions(DOCKERFILE.read_text(encoding="utf-8"))
    apt_runs = [i for i in instructions if i.startswith("RUN") and APT_UPGRADE in i]

    assert apt_runs, "runtime stage must run apt-get upgrade"
    assert any("APT_REFRESH_TOKEN" in run for run in apt_runs), (
        "the apt layer must reference APT_REFRESH_TOKEN so a per-run token "
        "invalidates BuildKit's cached upgrade layer"
    )
    assert "ARG APT_REFRESH_TOKEN=" in "\n".join(instructions), (
        "Dockerfile must declare APT_REFRESH_TOKEN with a non-empty default"
    )


def test_scan_workflow_forces_a_fresh_apt_layer_each_run() -> None:
    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = parsed["jobs"]["trivy-scan"]["steps"]
    build = next(step for step in steps if step.get("name") == "Build Docker image")
    build_args = build["with"]["build-args"]

    assert "APT_REFRESH_TOKEN=" in build_args
    assert "github.run_id" in build_args


def test_every_workflow_build_of_the_runtime_dockerfile_passes_the_token() -> None:
    """The gate must not validate a fresher artifact than CI ships.

    Any workflow building the top-level ``Dockerfile`` (the scanned target)
    has to forward the per-run token too, or its cached apt layer can keep
    stale Debian packages that the Trivy job would never see.
    """
    builds = []
    for workflow in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        parsed = yaml.safe_load(workflow.read_text(encoding="utf-8")) or {}
        for job in (parsed.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                with_ = step.get("with") or {}
                if with_.get("file") in {"Dockerfile", "./Dockerfile"}:
                    builds.append((workflow.name, step.get("name"), with_))

    assert builds, "expected at least one workflow to build ./Dockerfile"
    for workflow_name, step_name, with_ in builds:
        build_args = with_.get("build-args", "")
        assert "APT_REFRESH_TOKEN=" in build_args, (
            f"{workflow_name}:{step_name} builds ./Dockerfile without "
            "APT_REFRESH_TOKEN; see test_runtime_apt_layer_is_keyed_by_a_refresh_token"
        )
        assert "github.run_id" in build_args, (
            f"{workflow_name}:{step_name} must vary APT_REFRESH_TOKEN per run"
        )
