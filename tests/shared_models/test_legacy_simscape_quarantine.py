"""Legacy Simscape parity is a frozen fixture, not de Leva anthropometry."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "shared/models/legacy_simscape_parity/golf_humanoid_inertia.yaml"


def test_legacy_constants_are_quarantined_without_numerical_edits() -> None:
    assert not (ROOT / "shared/models/golf_humanoid_inertia.yaml").exists()
    digest = hashlib.sha256(LEGACY.read_text(encoding="utf-8").encode()).hexdigest()
    assert digest == "274b98c72cc44ec0e7985bc5e854924fc20a832309b6b14a85106f443099e73e"


def test_historical_drake_loader_uses_explicit_parity_fixture() -> None:
    from src.engines.physics_engines.drake.python.motion_matching.humanoid_urdf import (
        SHARED_INERTIA_YAML,
        load_humanoid_dimensions,
    )

    assert SHARED_INERTIA_YAML == LEGACY
    # Loading the relocated fixture must still resolve topology inertia refs.
    dimensions = load_humanoid_dimensions()
    assert dimensions.inertia["golfer"]["total_mass_kg"] == 77.6058178357468
    assert dimensions.inertia["RightHand"] != dimensions.inertia["LeftHand"]
