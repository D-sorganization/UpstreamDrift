"""Dockerfile.modular must COPY every hatch wheel force-include source."""

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]


def _required_sources() -> list[str]:
    """Return the repo paths that the wheel build force-includes."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = config["tool"]["hatch"]["build"]["targets"]["wheel"]
    return sorted(wheel["force-include"])


def _stage(name: str) -> str:
    """Return one Dockerfile.modular stage with line continuations joined."""
    text = (ROOT / "Dockerfile.modular").read_text(encoding="utf-8")
    text = re.sub(r"\\\r?\n", " ", text)
    for block in re.split(r"(?m)^(?=FROM\s)", text):
        header = block.partition("\n")[0].split()
        if header[-2:] == ["AS", name]:
            return block
    raise AssertionError(f"stage {name!r} not found")


def _copied(block: str) -> list[str]:
    """Return build-context sources copied by ``block`` (``--from`` excluded)."""
    sources: list[str] = []
    for line in block.splitlines():
        words = line.split()
        if words[:1] != ["COPY"] or any(w.startswith("--from") for w in words):
            continue
        paths = [w for w in words[1:] if not w.startswith("--")]
        sources.extend(paths[:-1])
    return sources


def _missing(sources: list[str], required: list[str]) -> list[str]:
    """Return required paths not covered by a copied file or directory."""
    return [
        path
        for path in required
        if not any(
            path == src or (src.endswith("/") and path.startswith(src))
            for src in sources
        )
    ]


def test_builder_copies_force_includes_before_real_install() -> None:
    block = _stage("builder")
    installs = [
        match.start()
        for match in re.finditer(r"(?m)^RUN .*install_features\.py.*$", block)
        if "--dry-run" not in match.group()
    ]
    assert installs, "builder stage has no real install step"
    before = block[: installs[0]]
    assert _missing(_copied(before), _required_sources()) == []


def test_runtime_copies_force_included_data_files() -> None:
    data = [p for p in _required_sources() if not p.endswith(".py")]
    assert data, "expected non-Python force-include sources"
    assert _missing(_copied(_stage("runtime")), data) == []
