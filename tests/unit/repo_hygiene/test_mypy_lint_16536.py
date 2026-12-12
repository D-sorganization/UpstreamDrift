"""Makefile mypy must be enforced, not advisory (#16536).

The lint target used ``mypy . --config-file pyproject.toml || true``,
which swallowed every mypy failure. It now runs the checked-in
baseline runner, which fails on new or stale mypy errors. The
hand_mobility torque-spec path must likewise not blanket-catch.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MAKEFILE = _REPO_ROOT / "Makefile"
_HAND_MOBILITY = (
    _REPO_ROOT / "src/engines/physics_engines/mujoco/python/hand_mobility.py"
)


def test_makefile_mypy_is_enforced_not_advisory() -> None:
    text = _MAKEFILE.read_text(encoding="utf-8")
    assert "run_full_mypy_baseline.py" in text
    for line in text.splitlines():
        command = line.strip().lstrip("@")
        if command.startswith(("mypy ", "python -m mypy", "python3 -m mypy")):
            assert "|| true" not in line, line


def test_hand_mobility_has_no_blanket_except() -> None:
    text = _HAND_MOBILITY.read_text(encoding="utf-8")
    assert "except Exception" not in text
