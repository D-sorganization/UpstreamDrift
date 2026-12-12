"""Clean-room container smoke test for a zero-extras example (#16552 item 4c).

The example under test (``examples/04_cross_engine_inverse_dynamics.py``) must
run against a *zero-extras* install: only the base dependency set declared in
``pyproject.toml``, no optional engine extras. This test builds the smallest
possible image (the repository's pinned Python base, nothing copied in),
mounts the checkout read-only, creates a fresh virtual environment inside the
container, installs the project with ``pip install <repo>`` (no extras), and
runs the example from a directory that cannot import the source tree.

Design by Contract:
    Preconditions: a Docker daemon, the pinned ``vendor/ud-tools`` submodule,
    and the example file.
    Postconditions: the example exits zero and reports the cross-engine
    inverse-dynamics result with torque units.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_RELATIVE = "examples/04_cross_engine_inverse_dynamics.py"
VENDOR_TOOLS = REPO_ROOT / "vendor" / "ud-tools" / "src" / "shared"

pytestmark = [pytest.mark.smoke, pytest.mark.slow]


def _docker_available() -> bool:
    """Return True when a Docker CLI and daemon are usable."""
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(
        ["docker", "info"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return probe.returncode == 0


def _pinned_base_image() -> str:
    """Return the first base image reference pinned by the repository Dockerfile.

    Reading the pin from ``Dockerfile`` keeps this smoke test on the same
    digest as the production image instead of duplicating it.
    """
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    match = re.search(r"(?m)^FROM\s+(\S+)\s+AS\s+builder\s*$", dockerfile)
    if match is None:
        raise AssertionError("Dockerfile has no 'FROM <image> AS builder' line")
    return match.group(1)


def _tools_attestations() -> dict[str, str]:
    """Return the content-bound pin the build hook accepts without Git metadata.

    A mounted checkout exposes no repository ``.git`` metadata to the
    container, so the build hook falls back to the same attestation the
    production image passes as build arguments.
    """
    gitlink = subprocess.run(
        ["git", "ls-tree", "HEAD", "--", "vendor/ud-tools"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    source_digest = subprocess.run(
        [
            sys.executable,
            "scripts/packaging/pinned_tools_provenance.py",
            "--root",
            "vendor/ud-tools",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        "UPSTREAMDRIFT_TOOLS_GITLINK_SHA": gitlink.stdout.split()[2],
        "UPSTREAMDRIFT_TOOLS_SOURCE_SHA256": source_digest.stdout.strip(),
    }


@pytest.mark.skipif(not _docker_available(), reason="Docker daemon is unavailable")
@pytest.mark.skipif(
    not VENDOR_TOOLS.is_dir(),
    reason="vendor/ud-tools submodule is not checked out",
)
@pytest.mark.timeout(1800)
def test_example_runs_in_zero_extras_container(tmp_path: Path) -> None:
    """The example must run from a fresh zero-extras install, not the source tree."""
    image = f"upstream-drift-zero-extras-smoke:{uuid.uuid4().hex[:12]}"
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        f"FROM {_pinned_base_image()}\n",
        encoding="utf-8",
    )

    subprocess.run(
        ["docker", "build", "-t", image, "-f", str(dockerfile), str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )

    # Copy the example out of the mount so ``sys.path[0]`` cannot reach source.
    script = textwrap.dedent(
        f"""
        set -euo pipefail
        test -f /src/{EXAMPLE_RELATIVE}
        python -m venv /tmp/clean-room
        /tmp/clean-room/bin/pip install --no-cache-dir /src
        cp /src/{EXAMPLE_RELATIVE} /tmp/example.py
        cd /tmp
        /tmp/clean-room/bin/python /tmp/example.py
        """
    )

    try:
        environment_args = [
            "-e",
            "SKIP_UI_BUILD=1",
            "-e",
            "PIP_DISABLE_PIP_VERSION_CHECK=1",
        ]
        for name, value in _tools_attestations().items():
            environment_args.extend(["-e", f"{name}={value}"])
        result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                *environment_args,
                "-v",
                f"{REPO_ROOT}:/src:ro",
                image,
                "bash",
                "-c",
                script,
            ],
            capture_output=True,
            text=True,
            timeout=1500,
        )
    finally:
        subprocess.run(
            ["docker", "image", "rm", "-f", image],
            capture_output=True,
            text=True,
            timeout=120,
        )

    assert result.returncode == 0, (
        "zero-extras container run failed\n"
        f"stdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )
    assert "cross-engine inverse dynamics: pass" in result.stdout.lower()
    assert "N·m" in result.stdout
