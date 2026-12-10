"""Contract: collecting a test package must not shadow optional engine imports.

pytest's default ``prepend`` import mode inserts the first ancestor of a test
module that has no ``__init__.py`` into ``sys.path``. When that directory also
holds siblings named after optional engine distributions, ``import opensim``
starts resolving against the *test tree* for every later test in the same
pytest-xdist worker. The engine-availability probes then report "installed",
the skip-gated native tests run against an empty namespace package and fail, and
the merge-group ``unit-test-gate`` shard ejects the pull request from the queue.

This is how #15635 was evicted five times by ``failed_checks`` on a head whose
own checks were green: adding ``tests/ui/engines/drake_native/__init__.py`` made
``tests/ui/engines`` the basedir, which exposed ``drake``, ``mujoco``,
``myosuite``, ``opensim`` and ``pinocchio`` -- even though that test module
itself skipped because Drake is not installed in the gate.

Refs #15635.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"

#: Optional engine distributions the suite skip-gates on. A directory placed on
#: ``sys.path`` must never expose one of these names.
ENGINE_IMPORT_NAMES = frozenset(
    {"drake", "pydrake", "mujoco", "myosuite", "opensim", "pinocchio"}
)


def _test_roots() -> list[Path]:
    """Return the configured collection roots, so the guard follows ``testpaths``."""
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    entries = config["tool"]["pytest"]["ini_options"]["testpaths"]
    return [REPO_ROOT / str(entry) for entry in entries]


def _basedir(module: Path, root: Path = REPO_ROOT) -> Path:
    """Return the directory pytest prepends to ``sys.path`` for ``module``."""
    current = module.parent
    while current != root and (current / "__init__.py").exists():
        current = current.parent
    return current


def _exposed_names(basedir: Path) -> set[str]:
    """Names that become importable once ``basedir`` sits on ``sys.path``."""
    return {item.name for item in basedir.iterdir() if item.is_dir()} | {
        item.stem for item in basedir.glob("*.py")
    }


def _offenders() -> dict[Path, set[str]]:
    offenders: dict[Path, set[str]] = {}
    for root in _test_roots():
        if not root.is_dir():
            continue
        for module in root.rglob("test_*.py"):
            basedir = _basedir(module)
            if basedir == REPO_ROOT:
                continue
            shadowed = _exposed_names(basedir) & ENGINE_IMPORT_NAMES
            if shadowed:
                offenders.setdefault(basedir, set()).update(shadowed)
    return offenders


def test_basedir_walk_matches_prepend_import_mode(tmp_path: Path) -> None:
    """The guard's own model of pytest's rule must not silently no-op."""
    chain = tmp_path / "tests" / "ui" / "engines"
    leaf = chain / "drake_native"
    leaf.mkdir(parents=True)
    (tmp_path / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (chain.parent / "__init__.py").write_text("", encoding="utf-8")
    (leaf / "__init__.py").write_text("", encoding="utf-8")
    module = leaf / "test_gui_e2e_15522.py"
    module.write_text("", encoding="utf-8")
    assert _basedir(module, root=tmp_path) == chain

    (chain / "__init__.py").write_text("", encoding="utf-8")
    assert _basedir(module, root=tmp_path) == tmp_path

    (leaf / "__init__.py").unlink()
    assert _basedir(module, root=tmp_path) == leaf


def test_no_collected_test_dir_shadows_an_engine_import_name() -> None:
    """Collecting any configured test must not put an engine name on sys.path."""
    offenders = _offenders()
    detail = "; ".join(
        f"{base.relative_to(REPO_ROOT).as_posix()} exposes "
        f"{sorted(names)} (first collected by "
        f"{sorted(p.relative_to(REPO_ROOT).as_posix() for p in base.rglob('test_*.py'))[:1]})"
        for base, names in sorted(offenders.items())
    )
    assert not offenders, (
        "pytest's prepend import mode adds these directories to sys.path, which "
        f"makes {sorted(ENGINE_IMPORT_NAMES)} resolve to the test tree instead of "
        f"the real optional engines, so native tests un-skip and fail: {detail}. "
        "Restore the package chain by adding an empty __init__.py to the listed "
        "directory (or drop it from the test package) so the basedir becomes the "
        "repository root."
    )
