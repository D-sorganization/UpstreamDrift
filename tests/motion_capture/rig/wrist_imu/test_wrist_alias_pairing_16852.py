"""Pairing the app's sensor names with the rig's wrist labels (#16852).

The rig never pairs wrists by report order: a guess labels the wrong wrist and
misreports the timing quality. These controls are synthetic so they do not
depend on what any particular sidecar build reports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.motion_capture.rig.wrist_imu.client import SidecarError
from src.motion_capture.rig.wrist_imu.session_run import (
    WristAliasMismatch,
    alias_notice,
    missing_wrists,
    pair_wrists,
)
from src.motion_capture.rig.wrist_imu.settings import (
    ALIASES_ENV_VAR,
    load_wrist_imu_settings,
)

pytestmark = pytest.mark.unit

BASE = load_wrist_imu_settings()
LEAD, TRAIL = BASE.expected_wrists


def _settings(**aliases: str) -> Any:
    return replace(BASE, wrist_aliases=tuple(aliases.items()))


def _health(*aliases: str, light: str = "green") -> dict[str, Any]:
    return {"sensors": [{"alias": a, "light": light, "message": a} for a in aliases]}


def test_reported_names_equal_labels_keep_their_identity() -> None:
    """A sidecar that reports the labels needs no map and loses nothing."""
    pairing = pair_wrists(_health(LEAD, TRAIL), BASE)
    assert dict(pairing.by_wire) == {LEAD: LEAD, TRAIL: TRAIL}
    assert pairing.labels == BASE.expected_wrists
    assert not pairing.mapped
    assert missing_wrists(_health(LEAD, TRAIL), BASE) == (pairing, [])


def test_reversed_report_order_pairs_by_the_declared_map() -> None:
    """Order is irrelevant: the operator's map decides which sensor is which."""
    settings = _settings(**{LEAD: "pod_one", TRAIL: "pod_two"})
    pairing = pair_wrists(_health("pod_two", "pod_one"), settings)
    assert dict(pairing.by_wire) == {"pod_one": LEAD, "pod_two": TRAIL}
    assert pairing.mapped


def test_reversed_report_order_without_a_map_is_a_typed_mismatch() -> None:
    """No map means no pairing, even when the counts happen to line up."""
    with pytest.raises(WristAliasMismatch) as raised:
        pair_wrists(_health("pod_two", "pod_one"), BASE)
    message = str(raised.value)
    assert "pod_two" in message and "pod_one" in message
    assert LEAD in message and TRAIL in message
    assert ALIASES_ENV_VAR in message
    assert "Nothing was recorded" in message


def test_exact_name_wins_over_a_map_entry_for_another_label() -> None:
    """A reported label is used as itself while the remaining wrist is mapped."""
    settings = _settings(**{TRAIL: "pod_two"})
    pairing = pair_wrists(_health(LEAD, "pod_two"), settings)
    assert dict(pairing.by_wire) == {LEAD: LEAD, "pod_two": TRAIL}


def test_partial_report_names_the_unpaired_wrist() -> None:
    """One exact match does not license a guess for the other wrist."""
    with pytest.raises(WristAliasMismatch) as raised:
        pair_wrists(_health(LEAD, "pod_one"), BASE)
    message = str(raised.value)
    assert TRAIL in message
    assert "pod_one" in message


def test_a_contradictory_map_entry_is_a_typed_mismatch() -> None:
    """Mapping a label away from a name the app also reports is ambiguous."""
    settings = _settings(**{LEAD: "pod_one"})
    with pytest.raises(WristAliasMismatch, match="conflicting wrist_aliases entry"):
        pair_wrists(_health(LEAD, TRAIL), settings)


def test_an_extra_reported_sensor_is_a_typed_mismatch() -> None:
    """A third sensor cannot be assigned to a two-wrist rig by position."""
    settings = _settings(**{LEAD: "pod_one", TRAIL: "pod_two"})
    with pytest.raises(WristAliasMismatch) as raised:
        pair_wrists(_health("pod_one", "pod_two", "pod_three"), settings)
    assert "pod_three" in str(raised.value)


def test_a_duplicate_reported_alias_is_rejected() -> None:
    """Two sensors with one name cannot be two wrists."""
    with pytest.raises(SidecarError, match="twice"):
        pair_wrists(_health("pod_one", "pod_one"), BASE)


def test_notice_names_each_mapped_name_and_its_label() -> None:
    """The console line says which reported name became which wrist."""
    settings = _settings(**{LEAD: "pod_one", TRAIL: "pod_two"})
    notice = alias_notice(pair_wrists(_health("pod_one", "pod_two"), settings))
    assert "pod_one as wrist_lead" in notice
    assert "pod_two as wrist_trail" in notice
