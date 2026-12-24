"""What MultiSenseGolf can and cannot support, per scored quantity (MPL-8).

The dataset has body sensor streams and launch-monitor outcomes, but no club
pose track (``club_tracking_mode`` is ``absent``), no force plates and no
equipment change. So no physics plant can be driven from it and no claim,
club delivery included, can be promoted from it. Only the baselines can be
compared with each other.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    ContractRecord,
    require_scored_unit,
    require_text,
)

__all__ = [
    "CLUB_DELIVERY_QUANTITIES",
    "ColumnAudit",
    "IdentifiabilityEntry",
    "MissingColumnsError",
    "audit_observed_columns",
    "expected_annotation_columns",
    "multisense_identifiability_audit",
    "physics_plant_blockers",
]

#: Scored quantities that describe the club at impact.
CLUB_DELIVERY_QUANTITIES: Final[frozenset[str]] = frozenset(
    {"club_speed", "attack_angle", "club_path", "face_angle", "dynamic_loft"}
)
_IDENTITY_COLUMNS: Final = (
    "Participant Number",
    "Swing Number",
    "Swing Start Time (s)",
)
_BLOCKERS: Final = (
    "MultiSenseGolf has no club pose track (club_tracking_mode=absent), so the "
    "grip-driven shaft plant cannot be driven from it",
    "MultiSenseGolf records one natural condition per participant and no "
    "equipment intervention, so there is no measured change to score",
)


@dataclass(frozen=True)
class IdentifiabilityEntry(ContractRecord):
    """Audit result for one scored quantity.

    Attributes:
        quantity: Scored quantity name.
        unit: Its SI unit.
        outcome_column: Annotation header that measures it, or ``None``.
        club_delivery: Whether it describes the club at impact.
        physics_plant_drivable: Always false for this dataset release.
        baseline_only_possible: Whether baselines can be compared on it.
        claim_promotable: Always false: no claim is promoted from this dataset.
        reason: Why.
    """

    quantity: str
    unit: str
    outcome_column: str | None
    club_delivery: bool
    physics_plant_drivable: bool
    baseline_only_possible: bool
    claim_promotable: bool
    reason: str

    def __post_init__(self) -> None:
        """Refuse an entry that claims more than the dataset supports."""
        require_scored_unit(self.quantity, self.unit)
        require_text(self.reason, "reason")
        for name in ("physics_plant_drivable", "claim_promotable"):
            if getattr(self, name) is not False:
                raise ContractError(f"{name} must be false for MultiSenseGolf")
        if self.baseline_only_possible != (self.outcome_column is not None):
            raise ContractError("a baseline needs exactly a measured outcome column")


def physics_plant_blockers() -> tuple[str, ...]:
    """Return the blockers a rung-2 scorecard on this dataset must carry."""
    return _BLOCKERS


def _column_map() -> dict[str, tuple[str, str]]:
    # Imported on use: the importer loads pandas and the Tools launch monitor.
    from src.tools.launch_monitor_model.multisense_golf import (
        MULTISENSE_GOLF_COLUMN_MAP,
    )

    return MULTISENSE_GOLF_COLUMN_MAP


def multisense_identifiability_audit() -> tuple[IdentifiabilityEntry, ...]:
    """Return one entry per scored quantity, in vocabulary order."""
    columns = {metric: header for header, (metric, _) in _column_map().items()}
    entries = []
    for quantity, unit in SCORED_QUANTITIES.items():
        column = columns.get(quantity)
        measured = (
            f"measured by '{column}'; only a baseline comparison is possible"
            if column
            else "no annotation column measures it, so nothing can be scored"
        )
        entries.append(
            IdentifiabilityEntry(
                quantity=quantity,
                unit=unit,
                outcome_column=column,
                club_delivery=quantity in CLUB_DELIVERY_QUANTITIES,
                physics_plant_drivable=False,
                baseline_only_possible=column is not None,
                claim_promotable=False,
                reason=f"{measured}; no club pose track and no intervention",
            )
        )
    return tuple(entries)


class MissingColumnsError(ContractError):
    """A required annotation column is absent.

    Attributes:
        missing: Required headers not found.
        unexpected: Headers found that the importer does not expect.
    """

    def __init__(self, missing: tuple[str, ...], unexpected: tuple[str, ...]) -> None:
        super().__init__(
            f"annotation table is missing {list(missing)}; "
            f"unexpected columns {list(unexpected)}"
        )
        self.missing = missing
        self.unexpected = unexpected


@dataclass(frozen=True)
class ColumnAudit:
    """Headers of a complete annotation table, sorted into used and unused."""

    matched: tuple[str, ...]
    unexpected: tuple[str, ...]


def expected_annotation_columns() -> tuple[str, ...]:
    """Return the headers the annotation importer requires."""
    return (*_IDENTITY_COLUMNS, *_column_map())


def audit_observed_columns(headers: Iterable[str]) -> ColumnAudit:
    """Compare a real file's header row with the expected columns.

    Raises:
        MissingColumnsError: If any required header is absent; a channel in
            another unit counts as absent.
        ContractError: If a header repeats.
    """
    observed = tuple(str(header).removeprefix("\ufeff") for header in headers)
    if len(set(observed)) != len(observed):
        raise ContractError("annotation headers repeat a column")
    expected = expected_annotation_columns()
    unexpected = tuple(header for header in observed if header not in expected)
    missing = tuple(header for header in expected if header not in observed)
    if missing:
        raise MissingColumnsError(missing, unexpected)
    return ColumnAudit(matched=expected, unexpected=unexpected)
