"""Core dependency floors that install/runtime code relies on (#16610).

PyYAML is imported at module load by core modules (for example
``src.config.parity_tolerances_loader`` and
``src.shared.python.engine_core.cross_engine_validator``), so it belongs in
``[project].dependencies`` rather than only in optional extras -- and the
locked runtime pin must satisfy the declared floor.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYYAML_FLOOR = (6, 0, 3)


def _core_dependencies() -> list[str]:
    data = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["dependencies"]


def _pyyaml_core_requirement() -> str:
    matches = [dep for dep in _core_dependencies() if dep.lower().startswith("pyyaml")]
    assert len(matches) == 1, f"expected one PyYAML core dependency, got {matches}"
    return matches[0]


def test_pyyaml_is_a_core_dependency() -> None:
    _pyyaml_core_requirement()


def test_pyyaml_core_floor_is_at_least_6_0_3() -> None:
    requirement = _pyyaml_core_requirement()
    match = re.search(r">=\s*(\d+)\.(\d+)\.(\d+)", requirement)
    assert match is not None, requirement
    assert tuple(int(part) for part in match.groups()) >= _PYYAML_FLOOR


def test_pyyaml_runtime_lock_satisfies_core_floor() -> None:
    lock = (_REPO_ROOT / "requirements.lock").read_text(encoding="utf-8")
    match = re.search(r"^pyyaml==(\d+)\.(\d+)\.(\d+)$", lock, re.MULTILINE)
    assert match is not None, "requirements.lock must pin pyyaml"
    assert tuple(int(part) for part in match.groups()) >= _PYYAML_FLOOR
