"""Shared vocabulary and record base for the Measured Prediction Loop (#17175).

The enumerations fix the words every record, schema and gate uses. The scored
quantity table is a static copy of the canonical launch-monitor names and SI
units owned by Tools (``launch_monitor.schema.METRICS``); a test compares the
two, so this package never has to import the vendored module.

:class:`ContractRecord` gives every record the same strict ``to_dict``,
``from_dict`` and ``digest``. The field checks raise ``ContractError`` directly
because scientific gates must hold even when contract checking is relaxed.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from enum import StrEnum
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self, TypeVar

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)

__all__ = [
    "ADMITTED_ADAPTATION_ASSUMPTIONS",
    "DECLARED_PRIOR",
    "LEAST_SQUARES_FIT",
    "PARAMETER_SOURCES",
    "PROMOTING_RUNGS",
    "SCORED_QUANTITIES",
    "SYNTHETIC_DATASET_ID",
    "AdaptationAssumption",
    "ClaimTier",
    "ContractRecord",
    "EvidenceRung",
    "MAX_MAGNITUDE",
    "PredictionStatus",
    "ScorecardVerdict",
    "SplitMode",
    "SplitRole",
    "is_scorable_quantity",
    "is_synthetic_dataset",
    "json_pointer",
    "non_finite_pointer",
    "record_digest",
    "plain_count",
    "plain_number",
    "require_count",
    "require_enum",
    "require_finite",
    "require_finite_mapping",
    "require_open_fraction",
    "require_pair",
    "require_parameter_source",
    "require_positive",
    "require_records",
    "require_scorable",
    "require_scored_unit",
    "require_sha256",
    "require_text",
    "require_text_tuple",
    "require_unit_mapping",
    "unique_keys",
]


class ClaimTier(StrEnum):
    """How strongly a published claim is supported."""

    VERIFIED = "verified"
    VALIDATED = "validated"
    EXPERIMENTAL = "experimental"


class AdaptationAssumption(StrEnum):
    """What the golfer is assumed to do when the equipment changes."""

    FIXED_HAND_MOTION = "fixed_hand_motion"
    FIXED_JOINT_TORQUES = "fixed_joint_torques"
    REOPTIMIZED = "reoptimized"


class EvidenceRung(StrEnum):
    """Kind of evidence behind a scorecard, weakest first."""

    SYNTHETIC = "synthetic"
    OPEN_DATA = "open_data"
    BENCH = "bench"
    PAIRED_STUDY = "paired_study"

    @property
    def level(self) -> int:
        """Rung number, from 1 (synthetic) to 4 (paired study)."""
        return list(type(self)).index(self) + 1


class PredictionStatus(StrEnum):
    """Whether a receipt carries a prediction or only the reasons it does not."""

    PREDICTED = "predicted"
    BLOCKED = "blocked"


class ScorecardVerdict(StrEnum):
    """Outcome of scoring predictions against held-out measurements."""

    PASSED = "passed"
    FAILED = "failed"
    BLOCKED = "blocked"
    INSUFFICIENT_DATA = "insufficient_data"


class SplitRole(StrEnum):
    """Which side of the pre-registered split a measurement belongs to."""

    CALIBRATION = "calibration"
    HELD_OUT = "held_out"


class SplitMode(StrEnum):
    """How calibration and held-out units are separated.

    The first two follow from a seeded hash and can be rebuilt. The third is a
    membership that the study design fixes, such as whole held-out shafts.
    """

    WITHIN_SUBJECT = "within_subject"
    BY_SUBJECT = "by_subject"
    DECLARED_BY_DESIGN = "declared_by_design"


ADMITTED_ADAPTATION_ASSUMPTIONS: Final[frozenset[AdaptationAssumption]] = frozenset(
    {AdaptationAssumption.FIXED_HAND_MOTION}
)
PROMOTING_RUNGS: Final[frozenset[EvidenceRung]] = frozenset({EvidenceRung.PAIRED_STUDY})

LEAST_SQUARES_FIT: Final = "least_squares_fit"
DECLARED_PRIOR: Final = "declared_prior"
PARAMETER_SOURCES: Final[frozenset[str]] = frozenset(
    {LEAST_SQUARES_FIT, DECLARED_PRIOR}
)

SCORED_QUANTITIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "club_speed": "m/s",
        "attack_angle": "rad",
        "club_path": "rad",
        "face_angle": "rad",
        "dynamic_loft": "rad",
        "ball_speed": "m/s",
        "launch_angle": "rad",
        "launch_direction": "rad",
        "back_spin": "rad/s",
        "side_spin": "rad/s",
        "spin_axis": "rad",
        "carry_distance": "m",
    }
)

#: ``dataset_id`` of every record that code generated instead of measuring.
SYNTHETIC_DATASET_ID: Final = "synthetic"

#: Largest number a record may hold. No physical quantity in SI units comes near it,
#: and products of its square with a count still fit a float, so that no gate or fit
#: can overflow on a number that was let in.
MAX_MAGNITUDE: Final = 1e50

_SHA256_PATTERN: Final = re.compile(r"[0-9a-f]{64}")
_PLACEHOLDER_SHA256: Final = "0" * 64

EnumT = TypeVar("EnumT", bound=StrEnum)
RecordT = TypeVar("RecordT")


#: ASCII digits only: ``\d`` alone also matches the digits of other scripts.
_PLAIN_NUMBER: Final = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", re.ASCII)
_PLAIN_COUNT: Final = re.compile(r"[+-]?\d+", re.ASCII)


def is_scorable_quantity(name: object) -> bool:
    """Return whether ``name`` is a measurable outcome that may be scored."""
    return isinstance(name, str) and name in SCORED_QUANTITIES


def is_synthetic_dataset(dataset_id: str) -> bool:
    """Return whether records of ``dataset_id`` were generated, not measured.

    Spelling variants count as synthetic, because taking generated data for
    measured data is the mistake that must not happen.
    """
    return dataset_id.strip().casefold() == SYNTHETIC_DATASET_ID


def require_scorable(name: str) -> str:
    """Return ``name`` if it may be scored.

    Raises:
        ScoringRefusedError: For joint torques, powers, muscle forces and every
            other name that is not in :data:`SCORED_QUANTITIES`.
    """
    if not is_scorable_quantity(name):
        raise ScoringRefusedError(
            f"{name!r} is not a scored quantity; only measurable outcomes are "
            f"scored, never internal loads: {sorted(SCORED_QUANTITIES)}"
        )
    return name


def require_scored_unit(quantity: str, unit: str) -> None:
    """Refuse a record whose quantity is unscorable or not in its SI unit."""
    if not is_scorable_quantity(quantity):
        raise ContractError(f"quantity {quantity!r} is not a scored quantity")
    expected = SCORED_QUANTITIES[quantity]
    if unit != expected:
        raise ContractError(f"{quantity} must be in {expected!r}, got {unit!r}")


def require_text(value: object, name: str) -> str:
    """Return ``value`` if it is a string with visible content."""
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string, got {value!r}")
    return value


def require_parameter_source(value: object, name: str) -> str:
    """Return ``value`` if it is one of :data:`PARAMETER_SOURCES`."""
    if not isinstance(value, str) or value not in PARAMETER_SOURCES:
        raise ContractError(
            f"{name} must be one of {sorted(PARAMETER_SOURCES)}, got {value!r}"
        )
    return value


def require_text_tuple(value: Iterable[str], name: str) -> tuple[str, ...]:
    """Return ``value`` as a tuple of non-empty strings (possibly empty)."""
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise ContractError(f"{name} must be a sequence of strings, got {value!r}")
    return tuple(require_text(item, f"{name}[{i}]") for i, item in enumerate(value))


def plain_number(text: str) -> float:
    """Return a number that a person typed, written with ASCII digits.

    ``45``, ``45.0``, ``+45``, ``.5``, ``5.`` and ``4.5e1`` are taken. ``float`` would
    also take "nan", "inf", "1_0" for ten, spaces around a number and the digits of
    other scripts.

    Raises:
        ValueError: If ``text`` is anything else.
    """
    if not _PLAIN_NUMBER.fullmatch(text):
        raise ValueError(f"{text[:40]!r} is not a plain number")
    return float(text)


def plain_count(text: str) -> int:
    """Return a whole number typed with ASCII digits and at most a sign.

    Raises:
        ValueError: If ``text`` is anything else.
    """
    if not _PLAIN_COUNT.fullmatch(text):
        raise ValueError(f"{text[:40]!r} is not a plain whole number")
    return int(text)


def require_finite(value: object, name: str) -> float:
    """Return ``value`` as a float up to :data:`MAX_MAGNITUDE` in size.

    Negative zero becomes zero.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ContractError(f"{name} does not fit a float") from exc
    if not math.isfinite(number):
        raise ContractError(f"{name} must be finite, got {number!r}")
    if abs(number) > MAX_MAGNITUDE:
        raise ContractError(f"{name} must be at most {MAX_MAGNITUDE:g} in size")
    # Records that compare equal must hash equal, and JSON keeps the sign of -0.0.
    return number + 0.0


def require_positive(value: object, name: str) -> float:
    """Return ``value`` as a finite float above zero."""
    number = require_finite(value, name)
    if number <= 0.0:
        raise ContractError(f"{name} must be positive, got {number!r}")
    return number


def require_open_fraction(value: object, name: str) -> float:
    """Return ``value`` as a float strictly between 0 and 1."""
    number = require_finite(value, name)
    if not 0.0 < number < 1.0:
        raise ContractError(f"{name} must lie in (0, 1), got {number!r}")
    return number


def require_pair(value: object, name: str) -> tuple[float, float]:
    """Return ``value`` as a finite ``(low, high)`` pair with ``low <= high``."""
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ContractError(f"{name} must be a (low, high) pair, got {value!r}")
    low, high = (require_finite(bound, name) for bound in value)
    if low > high:
        raise ContractError(f"{name} is reversed: {low} > {high}")
    return low, high


def require_records(
    value: object, record_type: type[RecordT], name: str
) -> tuple[RecordT, ...]:
    """Return ``value`` as a tuple whose items all are ``record_type``."""
    if not isinstance(value, list | tuple):
        raise ContractError(f"{name} must be a sequence, got {value!r}")
    for index, item in enumerate(value):
        if not isinstance(item, record_type):
            raise ContractError(f"{name}[{index}] must be a {record_type.__name__}")
    return tuple(value)


def require_count(value: object, name: str, minimum: int) -> int:
    """Return ``value`` as an integer of at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ContractError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def require_finite_mapping(value: object, name: str) -> Mapping[str, float]:
    """Return a read-only, key-sorted copy of a non-empty name to number mapping."""
    if not isinstance(value, Mapping) or not value:
        raise ContractError(f"{name} must be a non-empty mapping, got {value!r}")
    for key in value:
        require_text(key, f"{name} key")
    return MappingProxyType(
        {key: require_finite(value[key], f"{name}[{key!r}]") for key in sorted(value)}
    )


def require_unit_mapping(
    value: object, names: Iterable[str], name: str
) -> Mapping[str, str]:
    """Return a read-only copy of a mapping from exactly ``names`` to units."""
    wanted = sorted(names)
    if not isinstance(value, Mapping) or set(value) != set(wanted):
        raise ContractError(f"{name} must give one unit for each of {wanted}")
    return MappingProxyType(
        {key: require_text(value[key], f"{name}[{key!r}]") for key in wanted}
    )


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, refusing a repeated key; an ``object_pairs_hook``.

    ``json`` would silently keep the last of two values.

    Raises:
        ContractError: If a key occurs twice.
    """
    document = dict(pairs)
    if len(document) != len(pairs):
        names = [key for key, _ in pairs]
        repeated = sorted({key for key in names if names.count(key) > 1})
        raise ContractError(f"repeated key {repeated} in one JSON object")
    return document


def require_sha256(value: object, name: str) -> str:
    """Return ``value`` if it is a lowercase SHA-256 digest, not a placeholder."""
    if (
        not isinstance(value, str)
        or not _SHA256_PATTERN.fullmatch(value)
        or value == _PLACEHOLDER_SHA256
    ):
        raise ContractError(f"{name} must be a real SHA-256 hex digest, got {value!r}")
    return value


def require_enum(enum_type: type[EnumT], value: object, name: str) -> EnumT:
    """Return ``value`` as a member of ``enum_type``."""
    if isinstance(value, str):
        for member in enum_type:
            if member.value == value:
                return member
    allowed = [member.value for member in enum_type]
    raise ContractError(f"{name} must be one of {allowed}, got {value!r}")


def json_pointer(parts: Iterable[object]) -> str:
    """Return the RFC 6901 JSON pointer for a path; the root is ``""``."""
    escaped = (str(part).replace("~", "~0").replace("/", "~1") for part in parts)
    return "".join(f"/{part}" for part in escaped)


def non_finite_pointer(document: object) -> str | None:
    """Return the JSON pointer of the first non-finite float, or ``None``."""
    path = _non_finite_path(document, ())
    return None if path is None else json_pointer(path)


def _non_finite_path(node: object, path: tuple[object, ...]) -> tuple | None:
    if isinstance(node, float):
        return None if math.isfinite(node) else path
    children: Iterable[tuple[object, object]] = ()
    if isinstance(node, Mapping):
        children = node.items()
    elif isinstance(node, list | tuple):
        children = enumerate(node)
    for key, child in children:
        found = _non_finite_path(child, (*path, key))
        if found is not None:
            return found
    return None


def record_digest(document: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 of a JSON document, independent of key order.

    Raises:
        ContractError: If the document holds a non-finite float or a value that
            is not plain JSON.
    """
    pointer = non_finite_pointer(document)
    if pointer is not None:
        raise ContractError(f"cannot hash a non-finite number at {pointer!r}")
    # Imported on use: the helper's module loads SciPy, and importing this
    # package must stay cheap and headless.
    from src.shared.python.motion_matching.full_body_spec import canonical_sha256

    try:
        return canonical_sha256(document)
    except TypeError as exc:
        raise ContractError(f"cannot hash a non-JSON document: {exc}") from exc


def _plain(value: Any) -> Any:
    if isinstance(value, ContractRecord):
        # On the class, so that an attribute of the instance cannot replace it.
        return type(value).to_dict(value)
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class ContractRecord:
    """Base of every record: strict JSON round trip and canonical digest.

    Attributes:
        schema: Document identifier emitted as ``"schema"``. Empty for records
            that only occur nested inside another document.
    """

    schema: ClassVar[str] = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain JSON types."""
        document: dict[str, Any] = {"schema": self.schema} if self.schema else {}
        for item in fields(self):
            document[item.name] = _plain(getattr(self, item.name))
        return document

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the record from :meth:`to_dict` output.

        Raises:
            ContractError: On a wrong schema, a missing or unknown key, or any
                value the constructor refuses.
        """
        if not isinstance(document, Mapping):
            raise ContractError(f"{cls.__name__} document must be a mapping")
        names = {item.name for item in fields(cls)}
        expected = names | ({"schema"} if cls.schema else set())
        if set(document) != expected:
            missing = sorted(expected - set(document))
            unknown = sorted(map(str, set(document) - expected))
            raise ContractError(
                f"{cls.__name__} document: missing {missing}, unknown {unknown}"
            )
        if cls.schema and document["schema"] != cls.schema:
            raise ContractError(
                f"{cls.__name__} schema must be {cls.schema!r}, "
                f"got {document['schema']!r}"
            )
        return cls(**cls._decode({name: document[name] for name in names}))

    def digest(self) -> str:
        """Return the canonical SHA-256 of :meth:`to_dict`."""
        return record_digest(type(self).to_dict(self))

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Convert nested documents to records; overridden where needed."""
        return values

    @classmethod
    def _decode_many(cls, value: object, name: str) -> tuple[Self, ...]:
        """Decode a JSON array of this record."""
        if not isinstance(value, list | tuple):
            raise ContractError(f"{name} must be an array, got {value!r}")
        return tuple(cls.from_dict(item) for item in value)

    @classmethod
    def _decode_optional(cls, value: Any) -> Self | None:
        """Decode this record or ``null``."""
        return None if value is None else cls.from_dict(value)

    def _normalise(self, **values: object) -> None:
        """Store validated values; only for use inside ``__post_init__``."""
        for name, value in values.items():
            object.__setattr__(self, name, value)
