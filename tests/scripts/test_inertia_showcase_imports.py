"""Showcase entry points use the canonical trunk disclosure provider."""

from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("entry_point", ["plate", "verify"])
def test_showcase_imports_canonical_trunk_disclosure(entry_point: str) -> None:
    """Both labels and verification retain the same assumed-motion notice."""
    pytest.importorskip("mujoco")
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    from src.shared.python.motion_matching import trunk_motion

    module = importlib.import_module(f"scripts.inertia_showcase_{entry_point}")

    assert module.TRUNK_MOTION_NOTICE == trunk_motion.TRUNK_MOTION_NOTICE
    if entry_point == "verify":
        assert module.trunk_motion_record is trunk_motion.trunk_motion_record
