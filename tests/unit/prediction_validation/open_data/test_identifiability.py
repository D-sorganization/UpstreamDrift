"""The audit states what this dataset cannot support."""

from __future__ import annotations

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.identifiability import (
    CLUB_DELIVERY_QUANTITIES,
    IdentifiabilityEntry,
    MissingColumnsError,
    audit_observed_columns,
    expected_annotation_columns,
    multisense_identifiability_audit,
    physics_plant_blockers,
)
from src.shared.python.prediction_validation.vocabulary import SCORED_QUANTITIES
from src.tools.launch_monitor_model import multisense_golf

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _by_quantity() -> dict[str, IdentifiabilityEntry]:
    return {entry.quantity: entry for entry in multisense_identifiability_audit()}


def test_every_scored_quantity_is_audited_once() -> None:
    entries = multisense_identifiability_audit()
    assert [entry.quantity for entry in entries] == list(SCORED_QUANTITIES)
    assert all(entry.reason for entry in entries)


def test_measured_columns_follow_the_importer_map() -> None:
    mapped = {
        metric: header
        for header, (metric, _) in multisense_golf.MULTISENSE_GOLF_COLUMN_MAP.items()
    }
    for quantity, entry in _by_quantity().items():
        assert entry.outcome_column == mapped.get(quantity)
        assert entry.baseline_only_possible is (quantity in mapped)
    assert _by_quantity()["attack_angle"].outcome_column is None


def test_no_plant_can_be_driven_and_nothing_is_promotable() -> None:
    for entry in multisense_identifiability_audit():
        assert entry.physics_plant_drivable is False
        assert entry.claim_promotable is False


def test_club_delivery_claims_are_never_promotable() -> None:
    entries = _by_quantity()
    assert {q for q, e in entries.items() if e.club_delivery} == set(
        CLUB_DELIVERY_QUANTITIES
    )
    assert {"club_speed", "face_angle", "club_path"} <= CLUB_DELIVERY_QUANTITIES
    assert not any(entries[q].claim_promotable for q in CLUB_DELIVERY_QUANTITIES)


@pytest.mark.parametrize("field", ["claim_promotable", "physics_plant_drivable"])
def test_entry_refuses_to_claim_more(field: str) -> None:
    document = _by_quantity()["club_speed"].to_dict()
    with pytest.raises(ContractError, match=field):
        IdentifiabilityEntry.from_dict({**document, field: True})


def test_blockers_name_the_missing_evidence() -> None:
    text = " ".join(physics_plant_blockers())
    assert "club_tracking_mode=absent" in text
    assert "intervention" in text


def test_expected_columns_match_the_importer_requirements() -> None:
    assert expected_annotation_columns() == tuple(multisense_golf._REQUIRED)


def test_extra_columns_are_reported() -> None:
    headers = (
        "\ufeff" + multisense_golf._REQUIRED[0],
        *multisense_golf._REQUIRED[1:],
        "Lateral Distance (m)",
    )
    audit = audit_observed_columns(headers)
    assert audit.unexpected == ("Lateral Distance (m)",)
    assert audit.matched == expected_annotation_columns()


def test_missing_required_column_fails_closed_and_is_named() -> None:
    headers = [
        "Ball Speed (mph)" if h == "Ball Speed (m/s)" else h
        for h in multisense_golf._REQUIRED
    ]
    with pytest.raises(MissingColumnsError) as caught:
        audit_observed_columns(headers)
    assert caught.value.missing == ("Ball Speed (m/s)",)
    assert caught.value.unexpected == ("Ball Speed (mph)",)


def test_duplicate_headers_are_refused() -> None:
    headers = (*multisense_golf._REQUIRED, multisense_golf._REQUIRED[0])
    with pytest.raises(ContractError, match="repeat"):
        audit_observed_columns(headers)
