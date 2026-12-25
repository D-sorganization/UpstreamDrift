"""Measured outcomes, measured changes between conditions, and set identity."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Final, Self
from urllib.parse import quote

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    SplitRole,
    is_scorable_quantity,
    record_digest,
    require_count,
    require_enum,
    require_finite,
    require_scored_unit,
    require_sha256,
    require_text,
)

__all__ = [
    "MIN_SHOTS_PER_CONDITION",
    "MeasuredChange",
    "OutcomeMeasurement",
    "cell_unit_id",
    "measured_change",
    "measurement_set_digest",
]

#: A sample variance needs two shots.
MIN_SHOTS_PER_CONDITION: Final = 2


#: Fields only a randomised block study has.
_DESIGN_FIELDS: Final = ("block_id", "epoch_id", "instrument_id")


@dataclass(frozen=True)
class _DesignRecord(ContractRecord):
    """Record whose study-design fields are optional.

    They are left out of the document when unset, so records written before the
    fields existed load and keep their digest.
    """

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain JSON types, without unset design fields."""
        document = super().to_dict()
        for name in _DESIGN_FIELDS:
            if name in document and document[name] is None:
                del document[name]
        return document

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the record; an absent design field is unset."""
        if not isinstance(document, Mapping):
            raise ContractError(f"{cls.__name__} document must be a mapping")
        unset = dict.fromkeys(
            item.name for item in fields(cls) if item.name in _DESIGN_FIELDS
        )
        return super().from_dict({**unset, **document})

    def _check_design_fields(self) -> None:
        for item in fields(self):
            if item.name in _DESIGN_FIELDS and getattr(self, item.name) is not None:
                require_text(getattr(self, item.name), item.name)


@dataclass(frozen=True)
class OutcomeMeasurement(_DesignRecord):
    """One measured outcome of one shot, in SI units.

    Attributes:
        measurement_id: Identifier within the dataset.
        subject_id: Pseudonymous participant.
        condition_id: Equipment condition the shot was hit under.
        quantity: Scored quantity name.
        value: Measured value.
        unit: Canonical SI unit of the quantity.
        split_role: Side of the pre-registered split.
        source_sha256: Digest of the source file.
        dataset_id: Dataset the source belongs to.
        rights_status: Usage rights as recorded for the dataset.
        block_id: Randomised block of the shot.
        epoch_id: Interval between two events that can move the instrument's zero
            or gain.
        instrument_id: Instrument that reported the value. These three are
            optional here and required on the paired-study rung.
    """

    schema: ClassVar[str] = "ud-outcome-measurement/v1"

    measurement_id: str
    subject_id: str
    condition_id: str
    quantity: str
    value: float
    unit: str
    split_role: SplitRole
    source_sha256: str
    dataset_id: str
    rights_status: str
    block_id: str | None = None
    epoch_id: str | None = None
    instrument_id: str | None = None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        self._check_design_fields()
        for name in (
            "measurement_id",
            "subject_id",
            "condition_id",
            "dataset_id",
            "rights_status",
        ):
            require_text(getattr(self, name), name)
        require_scored_unit(self.quantity, self.unit)
        require_sha256(self.source_sha256, "source_sha256")
        self._normalise(
            value=require_finite(self.value, "value"),
            split_role=require_enum(SplitRole, self.split_role, "split_role"),
        )

    @property
    def shot_id(self) -> str:
        """Id of the shot in a hash split: no ``#<quantity>`` suffix.

        All outcomes of a shot therefore share its role.
        """
        return self.measurement_id.removesuffix(f"#{self.quantity}")

    @property
    def cell_id(self) -> str:
        """Id of the subject and condition in a declared split."""
        return cell_unit_id(self.subject_id, self.condition_id)


def cell_unit_id(subject_id: str, condition_id: str) -> str:
    """Return the id a declared split uses for one subject and condition."""
    return f"{quote(subject_id, safe='')}:{quote(condition_id, safe='')}"


@dataclass(frozen=True)
class MeasuredChange(_DesignRecord):
    """Measured difference of means between two conditions for one subject.

    ``dataset_id`` and ``rights_status`` are those of the shots, so generated
    numbers stay recognisable after they were averaged. ``block_id`` is the block
    all shots share, if the study has blocks.
    """

    unit_id: str
    subject_id: str
    quantity: str
    baseline_condition_id: str
    intervention_condition_id: str
    change: float
    standard_error: float
    n_baseline: int
    n_intervention: int
    split_role: SplitRole
    dataset_id: str
    rights_status: str
    block_id: str | None = None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        self._check_design_fields()
        for name in (
            "unit_id",
            "subject_id",
            "baseline_condition_id",
            "intervention_condition_id",
            "dataset_id",
            "rights_status",
        ):
            require_text(getattr(self, name), name)
        if not is_scorable_quantity(self.quantity):
            raise ContractError(f"quantity {self.quantity!r} is not a scored quantity")
        if self.baseline_condition_id == self.intervention_condition_id:
            raise ContractError("a change needs two different conditions")
        standard_error = require_finite(self.standard_error, "standard_error")
        if standard_error < 0.0:
            raise ContractError("standard_error must not be negative")
        self._normalise(
            change=require_finite(self.change, "change"),
            standard_error=standard_error,
            n_baseline=require_count(
                self.n_baseline, "n_baseline", MIN_SHOTS_PER_CONDITION
            ),
            n_intervention=require_count(
                self.n_intervention, "n_intervention", MIN_SHOTS_PER_CONDITION
            ),
            split_role=require_enum(SplitRole, self.split_role, "split_role"),
        )

    @property
    def cell_id(self) -> str:
        """Id of the subject and intervention condition in a declared split.

        The intervention condition is what such a split holds out. The baseline
        is usually a calibration condition that was measured again.
        """
        return cell_unit_id(self.subject_id, self.intervention_condition_id)


def _shared(measurements: Iterable[OutcomeMeasurement], name: str) -> Any:
    values = {getattr(measurement, name) for measurement in measurements}
    if len(values) != 1:
        raise ContractError(f"measurements mix {name}: {sorted(map(str, values))}")
    return values.pop()


def _refuse_repeats(measurements: Sequence[OutcomeMeasurement]) -> None:
    seen: set[tuple[str, str, str]] = set()
    for item in measurements:
        key = (item.dataset_id, item.measurement_id, item.quantity)
        if key in seen:
            raise ContractError(f"measurement counted twice: {key}")
        seen.add(key)


def measured_change(
    baseline: Sequence[OutcomeMeasurement],
    intervention: Sequence[OutcomeMeasurement],
) -> MeasuredChange:
    """Return the difference of means with its standard error.

    The standard error is ``sqrt(s0^2/n0 + s1^2/n1)`` with sample variances. The
    unit id is ``<subject>:<baseline>-><intervention>`` with each part
    percent-encoded, followed by ``@<block>`` if the shots have a block. It omits
    the quantity, so every outcome of one comparison belongs to the same split
    unit.

    Args:
        baseline: Shots under the baseline condition.
        intervention: Shots under the intervention condition.

    Raises:
        ContractError: With fewer than two shots on a side, a repeated shot, or
            mixed datasets, rights, quantities, subjects, split roles,
            blocks, epochs, instruments or conditions.
    """
    for name, side in (("baseline", baseline), ("intervention", intervention)):
        if len(side) < MIN_SHOTS_PER_CONDITION:
            raise ContractError(
                f"{name} needs at least {MIN_SHOTS_PER_CONDITION} shots, "
                f"got {len(side)}"
            )
    shots = (*baseline, *intervention)
    _refuse_repeats(shots)
    subject = _shared(shots, "subject_id")
    before = _shared(baseline, "condition_id")
    after = _shared(intervention, "condition_id")
    first = [shot.value for shot in baseline]
    second = [shot.value for shot in intervention]
    variance_of_difference = statistics.variance(first) / len(
        first
    ) + statistics.variance(second) / len(second)
    parts = [quote(part, safe="") for part in (subject, before, after)]
    block = _shared(shots, "block_id")
    for name in ("epoch_id", "instrument_id"):
        _shared(shots, name)
    suffix = "" if block is None else f"@{quote(block, safe='')}"
    return MeasuredChange(
        unit_id=f"{parts[0]}:{parts[1]}->{parts[2]}{suffix}",
        subject_id=subject,
        quantity=_shared(shots, "quantity"),
        baseline_condition_id=before,
        intervention_condition_id=after,
        change=statistics.fmean(second) - statistics.fmean(first),
        standard_error=math.sqrt(variance_of_difference),
        n_baseline=len(first),
        n_intervention=len(second),
        split_role=SplitRole(_shared(shots, "split_role")),
        dataset_id=_shared(shots, "dataset_id"),
        rights_status=_shared(shots, "rights_status"),
        block_id=block,
    )


def measurement_set_digest(measurements: Iterable[OutcomeMeasurement]) -> str:
    """Return the SHA-256 identity of a set of measurements, in any order.

    Raises:
        ContractError: If the set is empty or repeats a measurement.
    """
    items = tuple(measurements)
    if not items:
        raise ContractError("cannot identify an empty measurement set")
    _refuse_repeats(items)
    return record_digest({"measurements": sorted(item.digest() for item in items)})
