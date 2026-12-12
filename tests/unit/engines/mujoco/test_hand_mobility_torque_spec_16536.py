"""Malformed torque specs must raise field-specific errors (#16536).

``HandMobilitySource._resolve_torque_limits`` previously swallowed every
error from a spec ``subject`` block (blanket ``except Exception``) and
silently returned ``None``, so a malformed torque spec looked identical
to an intended no-torque-limits model.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.hand_mobility import (  # noqa: E402
    HandMobilitySource,
)

pytestmark = pytest.mark.unit

COORDS = ("TranslationX", "TranslationY", "TranslationZ")


def _source() -> HandMobilitySource:
    src = object.__new__(HandMobilitySource)
    src.coordinate_order = list(COORDS)
    return src


def test_missing_subject_field_raises_field_specific_error() -> None:
    spec = {
        "subject": {"stature_m": 1.8},
        "coordinate_order": list(COORDS),
    }
    with pytest.raises(ValueError, match="mass_kg"):
        _source()._resolve_torque_limits(None, spec)


def test_non_positive_subject_field_raises_field_specific_error() -> None:
    spec = {
        "subject": {"mass_kg": 70.0, "stature_m": -1.8},
        "coordinate_order": list(COORDS),
    }
    with pytest.raises(ValueError, match="stature_m"):
        _source()._resolve_torque_limits(None, spec)


def test_non_numeric_subject_field_raises_field_specific_error() -> None:
    spec = {
        "subject": {"mass_kg": "not-a-number", "stature_m": 1.8},
        "coordinate_order": list(COORDS),
    }
    with pytest.raises(ValueError, match="mass_kg"):
        _source()._resolve_torque_limits(None, spec)


def test_missing_coordinate_order_raises_field_specific_error() -> None:
    spec = {"subject": {"mass_kg": 70.0, "stature_m": 1.8}}
    with pytest.raises(ValueError, match="coordinate_order"):
        _source()._resolve_torque_limits(None, spec)


def test_no_subject_and_no_source_returns_none() -> None:
    assert _source()._resolve_torque_limits(None, {}) is None


def test_valid_spec_subject_returns_torque_limits() -> None:
    spec = {
        "subject": {"mass_kg": 70.0, "stature_m": 1.8},
        "coordinate_order": list(COORDS),
    }
    limits = _source()._resolve_torque_limits(None, spec)
    assert limits is not None
    assert limits.source_id == "loop_nullspace_registry"
