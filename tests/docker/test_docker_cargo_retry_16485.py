"""Cargo network resilience in the Dockerfile maturin build (UD #16485).

Transient crates.io stalls (a download transferring under the low-speed
limit for the default 30s Cargo HTTP timeout) killed the Docker image
build on main. The Dockerfile must raise Cargo's net retry/timeout
settings above their defaults and retry each maturin crate build a
bounded number of times, mirroring the rustup bootstrap retry pattern
in the same file.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "Dockerfile"


def _joined_instructions(path: Path) -> str:
    """Return the Dockerfile with backslash continuations folded and comments dropped."""
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


def _env_value(body: str, name: str) -> int:
    match = re.search(rf"{name}=(\d+)", body)
    assert match is not None, f"{name} must be set in the Dockerfile"
    return int(match.group(1))


def test_cargo_net_retry_raised_above_default() -> None:
    body = _joined_instructions(DOCKERFILE)
    # Cargo's built-in default is 2 retries; a transient crates.io stall
    # must not exhaust it and kill the maturin build.
    assert _env_value(body, "CARGO_NET_RETRY") >= 5


def test_cargo_http_timeout_raised_above_default() -> None:
    body = _joined_instructions(DOCKERFILE)
    # Cargo's built-in default is a 30s HTTP timeout; the observed
    # failure aborted a download that moved <10 bytes in 30s.
    assert _env_value(body, "CARGO_HTTP_TIMEOUT") >= 120


def test_maturin_build_is_retried_per_crate() -> None:
    body = _joined_instructions(DOCKERFILE)
    attempt_loop = re.search(r"for attempt in 1 2 3\b.*?maturin build", body)
    assert attempt_loop is not None, (
        "each maturin crate build must be wrapped in a bounded retry loop"
    )
    assert not re.search(r"maturin build[^;]*\|\|\s*exit 1", body), (
        "a single transient maturin failure must not abort the whole build"
    )


def test_maturin_retry_exhaustion_fails_the_build() -> None:
    body = _joined_instructions(DOCKERFILE)
    assert re.search(r"maturin build.*failed after 3 attempts", body, flags=re.DOTALL)
    assert re.search(r"built[^\n]*-ne 1[^\n]*exit 1", body)
