"""Pairing the app's sensor names with the rig's wrist labels (#16852).

The rig never pairs wrists by report order: a guess labels the wrong wrist and
misreports the timing quality. These controls are synthetic so they do not
depend on what any particular sidecar build reports.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.rig.wrist_imu.client import SidecarError
from src.motion_capture.rig.wrist_imu.session_run import (
    LocalDiagnostics,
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
SENTINEL = "planted-wire-sentinel-9f3c"


def _local(tmp_path: Path) -> LocalDiagnostics:
    return LocalDiagnostics(tmp_path / "local_diagnostics.log")


def _settings(**aliases: str) -> Any:
    return replace(BASE, wrist_aliases=tuple(aliases.items()))


def _health(*aliases: str, light: str = "green") -> dict[str, Any]:
    return {"sensors": [{"alias": a, "light": light} for a in aliases]}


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
    assert "pod_two" not in message and "pod_one" not in message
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
    assert "pod_one" not in message
    assert "unpaired wrists: wrist_trail" in message


def test_a_contradictory_map_entry_is_a_typed_mismatch() -> None:
    """Mapping a label away from a name the app also reports is ambiguous."""
    with pytest.raises(WristAliasMismatch, match="conflicting wrist_aliases entry"):
        pair_wrists(_health(LEAD, TRAIL), _settings(**{LEAD: "pod_one"}))


def test_an_extra_reported_sensor_is_a_typed_mismatch() -> None:
    """A third sensor cannot be assigned to a two-wrist rig by position."""
    settings = _settings(**{LEAD: "pod_one", TRAIL: "pod_two"})
    with pytest.raises(WristAliasMismatch) as raised:
        pair_wrists(_health("pod_one", "pod_two", "pod_three"), settings)
    message = str(raised.value)
    assert "pod_three" not in message
    assert "unexpected sensors: 1" in message


def test_a_duplicate_reported_alias_is_rejected() -> None:
    """Two sensors with one name cannot be two wrists."""
    with pytest.raises(SidecarError, match="twice"):
        pair_wrists(_health("pod_one", "pod_one"), BASE)


def test_notice_names_each_mapped_wrist_by_role_only() -> None:
    """The console line names the configured roles, never the app's names."""
    settings = _settings(**{LEAD: "pod_one", TRAIL: "pod_two"})
    notice = alias_notice(pair_wrists(_health("pod_one", "pod_two"), settings))
    assert LEAD in notice and TRAIL in notice
    assert "wrist_aliases" in notice
    assert "pod_one" not in notice and "pod_two" not in notice


def test_planted_wire_name_is_local_only_on_a_mapped_success(
    tmp_path: Path,
) -> None:
    """Both directions: the sentinel leaves no outward text but the local sink."""
    local = _local(tmp_path)
    settings = _settings(**{LEAD: SENTINEL, TRAIL: "pod_two"})
    pairing = pair_wrists(_health(SENTINEL, "pod_two"), settings, local=local)
    notice = alias_notice(pairing)
    assert SENTINEL not in notice
    assert SENTINEL not in repr(pairing)
    assert LEAD in notice and TRAIL in notice
    assert local.path is not None
    assert SENTINEL in local.path.read_text(encoding="utf-8")


def test_planted_wire_name_is_local_only_on_a_mismatch(tmp_path: Path) -> None:
    local = _local(tmp_path)
    with pytest.raises(WristAliasMismatch) as raised:
        pair_wrists(_health(SENTINEL, "pod_two"), BASE, local=local)
    message = str(raised.value)
    assert SENTINEL not in message
    assert LEAD in message and TRAIL in message
    assert local.path is not None
    assert SENTINEL in local.path.read_text(encoding="utf-8")


def test_planted_wire_name_is_local_only_on_a_duplicate(tmp_path: Path) -> None:
    local = _local(tmp_path)
    with pytest.raises(SidecarError, match="twice") as raised:
        pair_wrists(_health(SENTINEL, SENTINEL), BASE, local=local)
    assert SENTINEL not in str(raised.value)
    assert local.path is not None
    assert SENTINEL in local.path.read_text(encoding="utf-8")


def test_local_diagnostics_are_off_unless_configured() -> None:
    local = LocalDiagnostics()
    assert local.path is None
    local.note("the app reported some-wire-name")  # must not raise or write


def test_an_unwritable_local_sink_still_yields_the_typed_mismatch() -> None:
    """Refusal evidence is optional: a sink the file API rejects cannot swap it.

    ``LocalDiagnostics`` takes the operator's path, and a path the OS refuses
    fails with a ``ValueError``, not an ``OSError``. Written unguarded that error
    would reach the caller in place of ``WristAliasMismatch``, hiding the real
    reason the take stopped.
    """
    local = LocalDiagnostics(Path("local\0diagnostics.log"))
    with pytest.raises(WristAliasMismatch, match="Nothing was recorded") as raised:
        pair_wrists(_health(SENTINEL, "pod_two"), BASE, local=local)
    assert SENTINEL not in str(raised.value)


def test_a_sink_that_is_a_directory_still_yields_the_typed_mismatch(
    tmp_path: Path,
) -> None:
    """The same guarantee for the ordinary failure: the path is not a file."""
    with pytest.raises(WristAliasMismatch, match="Nothing was recorded"):
        pair_wrists(
            _health(SENTINEL, "pod_two"), BASE, local=LocalDiagnostics(tmp_path)
        )


def test_a_sink_failure_does_not_stop_a_mapped_take(tmp_path: Path) -> None:
    """The success path is just as indifferent to its optional diagnostics."""
    settings = _settings(**{LEAD: SENTINEL, TRAIL: "pod_two"})
    pairing = pair_wrists(
        _health(SENTINEL, "pod_two"), settings, local=LocalDiagnostics(tmp_path)
    )
    assert dict(pairing.by_wire) == {SENTINEL: LEAD, "pod_two": TRAIL}
