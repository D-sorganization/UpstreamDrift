"""Issue #16605: one anatomical sign authority for ``RScapInputX``.

The measured authority is ``coordinate_sign_map.COORDINATE_SIGN_MAP``: a
positive ``RScapInputX`` is elevation of the right shoulder. Every other
surface must agree with that single statement:

* ``wrist_scapula_rom.WRIST_SCAPULA_ROM`` (re-exported through
  ``range_of_motion.HUMAN_RANGES_DEG``) labels the negative side
  depression and the positive side elevation, with the same anatomical
  magnitudes as ``LScapInputX``;
* ``range_of_motion``'s module docstring states the same sense;
* ``src/config/golf_address_joint_norms.json`` carries no recorded
  conflict, and its row ``positive_is``/``sign_relation`` match the
  sign map;
* the anthro driver spec's ``coordinate_ranges_deg`` match the ROM table.

The forward-kinematics direction behind the sign-map row is pinned in
``test_full_body_coordinate_sign_map`` (compiled MuJoCo probe motion).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.motion_matching import range_of_motion
from src.shared.python.motion_matching.coordinate_sign_map import (
    COORDINATE_SIGN_MAP,
)
from src.shared.python.motion_matching.wrist_scapula_rom import WRIST_SCAPULA_ROM

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
ADDRESS_NORMS = ROOT / "src/config/golf_address_joint_norms.json"
DRIVER_SPEC = (
    ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
)
EXPECTED_RANGES_DEG = (-20.0, 35.0)  # depression .. elevation, positive is elevation


def test_sign_map_positive_rscap_is_elevation() -> None:
    row = COORDINATE_SIGN_MAP["RScapInputX"]
    assert row.meaning == "elevation of the right shoulder"
    assert COORDINATE_SIGN_MAP["LScapInputX"].meaning == (
        "elevation of the left shoulder"
    )


def test_wrist_scapula_rom_agrees_with_sign_map() -> None:
    rom = WRIST_SCAPULA_ROM["RScapInputX"]
    negative_side, positive_side = rom.motion.split("/")
    assert (negative_side, positive_side) == ("depression", "elevation")
    assert (rom.lower_deg, rom.upper_deg) == EXPECTED_RANGES_DEG
    left = WRIST_SCAPULA_ROM["LScapInputX"]
    assert (rom.lower_deg, rom.upper_deg) == (left.lower_deg, left.upper_deg)
    if rom.capture_observed is not None:
        c_lo, c_hi = rom.capture_observed
        assert rom.lower_deg <= c_lo and rom.upper_deg >= c_hi


def test_human_ranges_deg_agree_with_sign_map() -> None:
    assert range_of_motion.HUMAN_RANGES_DEG["RScapInputX"] == EXPECTED_RANGES_DEG
    assert range_of_motion.UPPER_RANGES_DEG["RScapInputX"] == EXPECTED_RANGES_DEG
    doc = range_of_motion.__doc__ or ""
    assert "right scapula elevation negative" not in doc
    assert "scapula elevation positive" in doc


def test_address_norms_carry_no_recorded_conflict() -> None:
    data = json.loads(ADDRESS_NORMS.read_text(encoding="utf-8"))
    assert "recorded_conflict" not in data["provenance"]
    row = data["joints"]["RScapInputX"]
    assert row["positive_is"] == COORDINATE_SIGN_MAP["RScapInputX"].meaning
    assert row["sign_relation"] == 1


def test_driver_spec_ranges_match_resolved_rom() -> None:
    spec = json.loads(DRIVER_SPEC.read_text(encoding="utf-8"))
    assert tuple(spec["coordinate_ranges_deg"]["RScapInputX"]) == EXPECTED_RANGES_DEG
