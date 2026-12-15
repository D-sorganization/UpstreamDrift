"""Every VERIFIED torque capacity reproduces its cited value (NSX-04, #12553).

Acceptance item "every VERIFIED entry has a citation, location and a
reproducing test" is machine-checked here instead of relying on scattered
per-source tests: the printed-value table in ``_cited_capacity_values`` must
cover exactly the registry's VERIFIED ``(joint_slot, direction)`` keys, and
each row must (a) cite the same source, (b) appear as printed in the recorded
``source.location`` text and (c) reproduce through ``capacity_for`` at the
registry reference subject.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.loop_nullspace.capacity import CapacitySubject, capacity_for
from tests.unit.loop_nullspace._cited_capacity_values import (
    CITED_VALUES,
    REFERENCE_MASS_KG,
    REFERENCE_STATURE_M,
    CitedValue,
    ReproductionRule,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / "src/config/loop_nullspace_registry.json"


def _entries() -> dict[tuple[str, str], dict]:
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return {(e["joint_slot"], e["direction"]): e for e in data["torque_capacity"]}


def _verified_keys() -> set[tuple[str, str]]:
    return {
        key for key, e in _entries().items() if e["verification_status"] == "VERIFIED"
    }


def test_every_verified_entry_is_in_the_cited_value_table() -> None:
    """The cited-value table and the VERIFIED registry rows are the same set."""
    verified = _verified_keys()
    tabled = set(CITED_VALUES)
    assert not verified - tabled, f"VERIFIED without a cited value: {verified - tabled}"
    assert not tabled - verified, f"tabled but not VERIFIED: {tabled - verified}"


@pytest.mark.parametrize(("slot", "direction"), sorted(CITED_VALUES))
def test_cited_value_is_printed_in_the_recorded_location(
    slot: str, direction: str
) -> None:
    """Each printed number in the table is quoted in the registry location."""
    cited = CITED_VALUES[(slot, direction)]
    entry = _entries()[(slot, direction)]
    assert entry["source"]["citation_id"] == cited.citation_id
    assert entry["assumed"] is False
    location = entry["source"]["location"]
    if cited.rule is ReproductionRule.BW_HEIGHT_C1:
        # Anderson 2007 Table 3 prints C1; the location names the row, not the
        # value, so the printed coefficient is matched against the rule instead.
        assert entry["scaling_rule"]["rule"] == "bw_height_normalized"
        assert entry["scaling_rule"]["coefficient"] == pytest.approx(
            cited.printed_values[0], abs=0.0
        )
        assert cited.location_anchor in location
        return
    for literal in cited.printed:
        assert literal in location, f"{slot}/{direction}: {literal!r} not quoted"


@pytest.mark.parametrize(("slot", "direction"), sorted(CITED_VALUES))
def test_capacity_reproduces_printed_value_through_scaling_rule(
    slot: str, direction: str
) -> None:
    """capacity_for at the reference subject returns the value the source prints."""
    cited: CitedValue = CITED_VALUES[(slot, direction)]
    subject = CapacitySubject(REFERENCE_MASS_KG, REFERENCE_STATURE_M)
    vec = capacity_for((slot,), subject, actuated=(slot,))
    got = (
        vec.tau_max_positive_nm if direction == "positive" else vec.tau_max_negative_nm
    )
    assert got[0] == pytest.approx(cited.expected_nm, abs=0.01)
    other = "negative" if direction == "positive" else "positive"
    both_verified = (slot, other) in CITED_VALUES
    assert (slot in vec.verified_slots) is both_verified
    assert (slot in vec.assumed_slots) is not both_verified


def test_cited_value_rejects_malformed_rows() -> None:
    """DbC: a cited row must carry a citation, printed numbers and a valid rule."""
    with pytest.raises(ValueError, match="citation_id"):
        CitedValue("", ("1.0",), ReproductionRule.ABSOLUTE_NM)
    with pytest.raises(ValueError, match="printed"):
        CitedValue("CIT-X", (), ReproductionRule.ABSOLUTE_NM)
    with pytest.raises(ValueError, match="finite positive"):
        CitedValue("CIT-X", ("-3",), ReproductionRule.ABSOLUTE_NM)
    with pytest.raises(ValueError, match="exactly one"):
        CitedValue("CIT-X", ("1.0", "2.0"), ReproductionRule.ABSOLUTE_NM)
    with pytest.raises(ValueError, match="location_anchor"):
        CitedValue("CIT-X", ("0.1",), ReproductionRule.BW_HEIGHT_C1)
    with pytest.raises(TypeError, match="ReproductionRule"):
        CitedValue("CIT-X", ("1.0",), "absolute")  # type: ignore[arg-type]
