"""Shaft bench record and its bridge to the existing shaft model (MPL-11, #17186).

A record holds what a shaft bench measured, in SI units, with the evidence that
deferred-validation record DV-17186 asks for. No bench data exists yet: this
module defines the document and refuses anything that only looks like a
measurement.

What the existing physics can and cannot take from a record:
``club_shaft_chain.build_shaft_chain`` derives its stiffness profile from a
generic tapered tube calibrated to a flex frequency rating. It has no input for a
measured ``EI(s)`` or ``GJ(s)``. The only honest bridge today is
:func:`stiffness_scale_from_bench`, one number that matches one frequency. The
remaining gap of #17186 is a chain builder that lumps a measured profile, and a
profile status that lets a receipt declare the shaft as bench-measured.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, Self

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
)
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    require_count,
    require_finite,
    require_sha256,
    require_text,
    unique_keys,
)

if TYPE_CHECKING:
    from src.shared.python.motion_matching.club_models import ClubSpec

__all__ = [
    "BENCH_RECORD_SCHEMA_NAME",
    "CONSISTENCY_TOLERANCE",
    "MIN_BENCH_REPEATS",
    "PLAUSIBLE_BENCH_VALUES",
    "BenchConsistency",
    "BenchProcedure",
    "BenchProfile",
    "BenchQuantity",
    "BenchStation",
    "ClampedFrequency",
    "ShaftBenchRecord",
    "TorsionGauge",
    "clamped_frequency_from_ei",
    "consistency_check",
    "ei_at",
    "load_bench_record",
    "require_bench_evidence",
    "stiffness_scale_from_bench",
]

BENCH_RECORD_SCHEMA_NAME: Final = "shaft-bench-record-v1"
#: DV-17186, "Measurements Required per Shaft": each quantity is repeated at
#: least three times with the shaft removed and remounted.
MIN_BENCH_REPEATS: Final = 3
#: A standard deviation needs two values, also in a synthetic example.
_MIN_REPEATS_FOR_SD: Final = 2
#: ASSUMED relative frequency difference above which a record is flagged. It
#: corresponds to about 10 percent in stiffness. Not derived from bench data.
CONSISTENCY_TOLERANCE: Final = 0.05
#: Largest part of the free length, at the tip, without measured EI. Under a tip
#: load a gap of fraction ``g`` holds ``g**3`` of a uniform shaft's compliance, so
#: 0.8 percent here; next to the clamp the same gap would hold almost half.
MAX_TIP_GAP_FRACTION: Final = 0.2
#: Club and bench shaft must be the same shaft for a stiffness transfer. One
#: percent in length is about three percent in stiffness.
LENGTH_MATCH_TOLERANCE: Final = 0.01
#: The shaft is a small part of the vibrating mass, so its density matters less.
DENSITY_MATCH_TOLERANCE: Final = 0.10

#: What a golf shaft and its frequency test can be, in the units of the record. The
#: bounds are wide and only catch another unit: grams, ounces, inches, centimetres,
#: cycles per minute or pound-force square inches typed without conversion.
PLAUSIBLE_BENCH_VALUES: Final[Mapping[str, tuple[float, float]]] = {
    "length": (0.5, 1.5),
    "mass": (0.02, 0.25),
    "clamped_frequency": (0.5, 20.0),
    "tip_mass_kg": (0.005, 1.0),
    "stiffness": (0.05, 200.0),
}

_METRE: Final = "m"
_KILOGRAM: Final = "kg"
_HERTZ: Final = "Hz"
_STIFFNESS: Final = "N m^2"
_SYNTHETIC: Final = "synthetic"
_PLACEHOLDER: Final = re.compile(r"\s*<.*>\s*", re.DOTALL)
#: Any density works: the equivalent tube fixes the product density times area.
_EQUIVALENT_DENSITY_KG_M3: Final = 1750.0


def _positive(value: object, name: str) -> float:
    number = require_finite(value, name)
    if not number > 0.0:
        raise ContractError(f"{name} must be positive, got {number}")
    return number


def _spread(repeat_sd: object, uncertainty: object, name: str) -> tuple[float, float]:
    """Check a repeat standard deviation (zero allowed) and an uncertainty."""
    deviation = require_finite(repeat_sd, f"{name} repeat_sd")
    if deviation < 0.0:
        raise ContractError(f"{name} repeat_sd must not be negative")
    return deviation, _positive(uncertainty, f"{name} standard_uncertainty")


def _require_type(value: object, kind: type, name: str) -> None:
    if not isinstance(value, kind):
        raise ContractError(f"{name} must be a {kind.__name__}, got {value!r}")


def _require_unit(unit: object, expected: str, name: str) -> None:
    if unit != expected:
        raise ContractError(f"{name} must be in {expected!r}, got {unit!r}")


@dataclass(frozen=True)
class BenchProcedure(ContractRecord):
    """How a quantity was measured.

    Attributes:
        instrument: Instrument description.
        calibration_date: Calibration date of the instrument, as free text.
        method: Method description, including the applied loads.
        repeats: Number of repeats.
        remounted_between_repeats: Whether the shaft was removed and remounted
            before every repeat, so that the spread includes setup variation.
    """

    instrument: str
    calibration_date: str
    method: str
    repeats: int
    remounted_between_repeats: bool

    def __post_init__(self) -> None:
        """Validate the fields."""
        for name in ("instrument", "calibration_date", "method"):
            require_text(getattr(self, name), name)
        if not isinstance(self.remounted_between_repeats, bool):
            raise ContractError("remounted_between_repeats must be true or false")
        self._normalise(
            repeats=require_count(self.repeats, "repeats", _MIN_REPEATS_FOR_SD)
        )

    def texts(self) -> tuple[str, ...]:
        """Return the free-text fields."""
        return (self.instrument, self.calibration_date, self.method)


@dataclass(frozen=True)
class BenchQuantity(ContractRecord):
    """One measured positive scalar with its spread and procedure.

    Attributes:
        value: Mean over the repeats.
        unit: SI unit; the enclosing record fixes which one.
        repeat_sd: Standard deviation across the repeats, in ``unit``.
        standard_uncertainty: Standard uncertainty of ``value``. It cannot be
            below ``repeat_sd / sqrt(repeats)``.
        procedure: How the value was measured.
    """

    value: float
    unit: str
    repeat_sd: float
    standard_uncertainty: float
    procedure: BenchProcedure

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        _require_type(self.procedure, BenchProcedure, "procedure")
        require_text(self.unit, "unit")
        deviation, uncertainty = _spread(
            self.repeat_sd, self.standard_uncertainty, "quantity"
        )
        _require_covers_repeats(deviation, uncertainty, self.procedure, "quantity")
        self._normalise(
            value=_positive(self.value, "value"),
            repeat_sd=deviation,
            standard_uncertainty=uncertainty,
        )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return values | {"procedure": BenchProcedure.from_dict(values["procedure"])}


def _require_covers_repeats(
    deviation: float, uncertainty: float, procedure: BenchProcedure, name: str
) -> None:
    # The slack only absorbs a value rounded to four digits in the document.
    if uncertainty < 0.999 * deviation / math.sqrt(procedure.repeats):
        raise ContractError(
            f"{name} standard_uncertainty is below repeat_sd / sqrt(repeats)"
        )


@dataclass(frozen=True)
class BenchStation(ContractRecord):
    """Stiffness at one position measured from the butt end."""

    position_m: float
    value: float
    repeat_sd: float
    standard_uncertainty: float

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        position = require_finite(self.position_m, "position_m")
        if position < 0.0:
            raise ContractError("position_m is measured from the butt, so not negative")
        deviation, uncertainty = _spread(
            self.repeat_sd, self.standard_uncertainty, "station"
        )
        self._normalise(
            position_m=position,
            value=_positive(self.value, "station value"),
            repeat_sd=deviation,
            standard_uncertainty=uncertainty,
        )


@dataclass(frozen=True)
class BenchProfile(ContractRecord):
    """Stiffness at stations along the shaft.

    Attributes:
        unit: ``N m^2``.
        span_start_m: Start of the span the stations are declared to cover.
        span_end_m: End of that span. Values are interpolated only inside it.
        test_span_m: Support span of a bending test, or the loaded length of a
            torsion test, at each station.
        stations: At least two, at strictly increasing positions.
        procedure: How the stations were measured.
    """

    unit: str
    span_start_m: float
    span_end_m: float
    test_span_m: float
    stations: tuple[BenchStation, ...]
    procedure: BenchProcedure

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        _require_type(self.procedure, BenchProcedure, "procedure")
        _require_unit(self.unit, _STIFFNESS, "a stiffness profile")
        if not isinstance(self.stations, list | tuple) or len(self.stations) < 2:
            raise ContractError("a stiffness profile needs at least two stations")
        for station in self.stations:
            _require_type(station, BenchStation, "station")
            _require_covers_repeats(
                station.repeat_sd,
                station.standard_uncertainty,
                self.procedure,
                f"station at {station.position_m} m",
            )
        positions = [station.position_m for station in self.stations]
        if any(b <= a for a, b in zip(positions[:-1], positions[1:], strict=True)):
            raise ContractError("station positions must be strictly increasing")
        start = require_finite(self.span_start_m, "span_start_m")
        end = require_finite(self.span_end_m, "span_end_m")
        if not positions[0] <= start < end <= positions[-1]:
            raise ContractError(
                f"stations from {positions[0]} to {positions[-1]} m do not cover the "
                f"declared span {start} to {end} m"
            )
        self._normalise(
            span_start_m=start,
            span_end_m=end,
            test_span_m=_positive(self.test_span_m, "test_span_m"),
            stations=tuple(self.stations),
        )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return values | {
            "stations": BenchStation._decode_many(values["stations"], "stations"),
            "procedure": BenchProcedure.from_dict(values["procedure"]),
        }


@dataclass(frozen=True)
class TorsionGauge(ContractRecord):
    """One torsional stiffness averaged over a gauge length."""

    stiffness: BenchQuantity
    gauge_length_m: float

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        _require_type(self.stiffness, BenchQuantity, "stiffness")
        _require_unit(self.stiffness.unit, _STIFFNESS, "torsional stiffness")
        self._normalise(gauge_length_m=_positive(self.gauge_length_m, "gauge_length_m"))

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return values | {"stiffness": BenchQuantity.from_dict(values["stiffness"])}


@dataclass(frozen=True)
class ClampedFrequency(ContractRecord):
    """First cantilever bending frequency with its test set-up.

    Attributes:
        frequency: Frequency in Hz.
        clamp_length_m: Length held in the clamp, from the butt end.
        tip_mass_kg: Mass fixed at the tip.
    """

    frequency: BenchQuantity
    clamp_length_m: float
    tip_mass_kg: float

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        _require_type(self.frequency, BenchQuantity, "frequency")
        _require_unit(self.frequency.unit, _HERTZ, "clamped frequency")
        self._normalise(
            clamp_length_m=_positive(self.clamp_length_m, "clamp_length_m"),
            tip_mass_kg=_positive(self.tip_mass_kg, "tip_mass_kg"),
        )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return values | {"frequency": BenchQuantity.from_dict(values["frequency"])}


@dataclass(frozen=True, kw_only=True)
class ShaftBenchRecord(ContractRecord):
    """Bench measurements of one shaft. All positions are from the butt end.

    Attributes:
        shaft_id: Identifier of the individual shaft.
        description: Make, model and marking.
        trim_state: Trim and assembly state as measured.
        bending_plane: Bending plane or clocking of the bending tests.
        length: Shaft length, m.
        mass: Shaft mass, kg.
        balance_point: Balance point from the butt, m.
        clamped_frequency: Clamped frequency, Hz, with clamp length and tip mass.
        bending_stiffness: ``EI`` stations, N m^2.
        torsional_stiffness: ``GJ`` stations, or one value over a gauge length.
        measured_on: Date of the measurements, free text.
        operator: Accountable person, free text.
        raw_data_reference: Where the raw loads, deflections and twists are kept.
        raw_data_sha256: Digest of the raw data; required when ``measured``.
        measured: True only for values taken from a physical shaft.

    Raises:
        ContractError: On any invalid value, or on a synthetic record that claims
            to be measured or a measured one below the DV-17186 minimum.
    """

    schema: ClassVar[str] = "ud-shaft-bench-record/v1"

    shaft_id: str
    description: str
    trim_state: str
    bending_plane: str
    length: BenchQuantity
    mass: BenchQuantity
    balance_point: BenchQuantity
    clamped_frequency: ClampedFrequency
    bending_stiffness: BenchProfile
    torsional_stiffness: BenchProfile | TorsionGauge
    measured_on: str
    operator: str
    raw_data_reference: str
    raw_data_sha256: str | None
    measured: bool

    def __post_init__(self) -> None:
        """Validate the fields, the geometry and the measured flag."""
        for text in self._texts():
            require_text(text, "text field")
        for name, unit in (
            ("length", _METRE),
            ("mass", _KILOGRAM),
            ("balance_point", _METRE),
        ):
            quantity = getattr(self, name)
            _require_type(quantity, BenchQuantity, name)
            _require_unit(quantity.unit, unit, name)
        _require_type(self.clamped_frequency, ClampedFrequency, "clamped_frequency")
        _require_type(self.bending_stiffness, BenchProfile, "bending_stiffness")
        if not isinstance(self.torsional_stiffness, BenchProfile | TorsionGauge):
            raise ContractError("torsional_stiffness must be a profile or a gauge")
        if not isinstance(self.measured, bool):
            raise ContractError("measured must be true or false")
        if self.raw_data_sha256 is not None:
            require_sha256(self.raw_data_sha256, "raw_data_sha256")
        self._check_plausible()
        self._check_geometry()
        if self.measured:
            self._check_measured()
        elif _SYNTHETIC not in self.description.lower():
            raise ContractError(
                "a record that is not measured must say 'synthetic' in its description"
            )

    @classmethod
    def synthetic_example(cls, **fields: Any) -> Self:
        """Build a clearly labelled example that is never evidence.

        Args:
            **fields: Every field except ``measured`` and ``raw_data_sha256``. The
                description is prefixed with ``SYNTHETIC EXAMPLE``.
        """
        reserved = {"measured", "raw_data_sha256"} & set(fields)
        if reserved:
            raise ContractError(f"a synthetic example fixes {sorted(reserved)}")
        described = require_text(fields.pop("description", None), "description")
        return cls(
            **fields,
            description=f"SYNTHETIC EXAMPLE, not a measurement: {described}",
            raw_data_sha256=None,
            measured=False,
        )

    def _texts(self) -> tuple[str, ...]:
        return (
            self.shaft_id,
            self.description,
            self.trim_state,
            self.bending_plane,
            self.measured_on,
            self.operator,
            self.raw_data_reference,
        )

    def _procedures(self) -> dict[str, BenchProcedure]:
        torsion = self.torsional_stiffness
        frequency = self.clamped_frequency.frequency
        return {
            "length": self.length.procedure,
            "mass": self.mass.procedure,
            "balance_point": self.balance_point.procedure,
            "clamped_frequency": frequency.procedure,
            "bending_stiffness": self.bending_stiffness.procedure,
            "torsional_stiffness": (
                torsion.stiffness.procedure
                if isinstance(torsion, TorsionGauge)
                else torsion.procedure
            ),
        }

    def _check_plausible(self) -> None:
        """Refuse a value that only another unit explains."""
        test = self.clamped_frequency
        values = [
            ("length", self.length.value, _METRE),
            ("mass", self.mass.value, _KILOGRAM),
            ("clamped_frequency", test.frequency.value, _HERTZ),
            ("tip_mass_kg", test.tip_mass_kg, _KILOGRAM),
        ]
        for profile in (self.bending_stiffness, self.torsional_stiffness):
            if isinstance(profile, TorsionGauge):
                values.append(("stiffness", profile.stiffness.value, _STIFFNESS))
            else:
                values += [("stiffness", s.value, _STIFFNESS) for s in profile.stations]
        for name, value, unit in values:
            low, high = PLAUSIBLE_BENCH_VALUES[name]
            if not low <= value <= high:
                raise ContractError(
                    f"{name} {value:g} {unit} lies outside {low:g} to {high:g} {unit}, "
                    "which no golf shaft does; check the unit"
                )

    def _check_geometry(self) -> None:
        length = self.length.value
        inside = {
            "balance_point": self.balance_point.value,
            "clamp_length_m": self.clamped_frequency.clamp_length_m,
        }
        for name, value in inside.items():
            if not value < length:
                raise ContractError(f"{name} {value} m is outside the {length} m shaft")
        torsion = self.torsional_stiffness
        extents = {"bending test span": self.bending_stiffness.test_span_m}
        if isinstance(torsion, TorsionGauge):
            extents["torsion gauge length"] = torsion.gauge_length_m
        else:
            extents["torsion test span"] = torsion.test_span_m
            extents["last GJ station"] = torsion.stations[-1].position_m
        extents["last EI station"] = self.bending_stiffness.stations[-1].position_m
        for name, value in extents.items():
            if value > length:
                raise ContractError(f"{name} {value} m is outside the {length} m shaft")

    def _check_measured(self) -> None:
        if self.raw_data_sha256 is None:
            raise ContractError("a measured record needs the digest of its raw data")
        texts = list(self._texts())
        for name, procedure in self._procedures().items():
            texts += procedure.texts()
            if procedure.repeats < MIN_BENCH_REPEATS:
                raise ContractError(
                    f"{name} has {procedure.repeats} repeats; DV-17186 requires at "
                    f"least {MIN_BENCH_REPEATS}"
                )
            if not procedure.remounted_between_repeats:
                raise ContractError(
                    f"{name}: DV-17186 requires remounting the shaft between repeats"
                )
        for text in texts:
            if _SYNTHETIC in text.lower():
                raise ContractError(f"a synthetic record is not measured: {text!r}")
            if _PLACEHOLDER.fullmatch(text):
                raise ContractError(f"a placeholder was left in the record: {text!r}")

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        torsion = values["torsional_stiffness"]
        is_profile = isinstance(torsion, Mapping) and "stations" in torsion
        kind = BenchProfile if is_profile else TorsionGauge
        return values | {
            "length": BenchQuantity.from_dict(values["length"]),
            "mass": BenchQuantity.from_dict(values["mass"]),
            "balance_point": BenchQuantity.from_dict(values["balance_point"]),
            "clamped_frequency": ClampedFrequency.from_dict(
                values["clamped_frequency"]
            ),
            "bending_stiffness": BenchProfile.from_dict(values["bending_stiffness"]),
            "torsional_stiffness": kind.from_dict(torsion),
        }


def load_bench_record(path: Path) -> ShaftBenchRecord:
    """Read a record file, apply the committed JSON schema, then the record rules.

    Raises:
        ContractError: If the file is not JSON, or either check refuses it.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
        document = json.loads(text, object_pairs_hook=unique_keys)
    except ValueError as exc:
        raise ContractError(f"{path} is not a JSON document: {exc}") from exc
    validate_document(BENCH_RECORD_SCHEMA_NAME, document)
    return ShaftBenchRecord.from_dict(document)


def require_bench_evidence(record: ShaftBenchRecord) -> ShaftBenchRecord:
    """Return ``record`` if it may be used as bench evidence.

    Raises:
        PredictionValidationError: If the record is a synthetic example.
    """
    _require_type(record, ShaftBenchRecord, "record")
    if not record.measured:
        raise PredictionValidationError(
            f"shaft {record.shaft_id!r} is a synthetic example, not bench evidence"
        )
    return record


def ei_at(
    record: ShaftBenchRecord, positions_m: Sequence[float] | NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``EI`` in N m^2 at positions from the butt, piecewise linear.

    Raises:
        ContractError: If a position is not finite or lies outside the declared
            span. Nothing is extrapolated.
    """
    _require_type(record, ShaftBenchRecord, "record")
    profile = record.bending_stiffness
    where = np.asarray(positions_m, dtype=float)
    inside = (where >= profile.span_start_m) & (where <= profile.span_end_m)
    if where.size == 0 or not np.all(inside):  # NaN compares false
        raise ContractError(
            f"EI is measured only from {profile.span_start_m} to "
            f"{profile.span_end_m} m; extrapolation is refused"
        )
    return np.interp(
        where,
        [station.position_m for station in profile.stations],
        [station.value for station in profile.stations],
    )


@dataclass(frozen=True)
class BenchConsistency:
    """Agreement between the measured frequency and the measured stiffness.

    Attributes:
        measured_hz: Measured clamped frequency.
        implied_hz: Frequency implied by ``EI(s)``, shaft mass and tip mass.
        relative_difference: ``implied_hz / measured_hz - 1``.
        tolerance: Declared tolerance on its size.
        consistent: Whether the size is within the tolerance. A flag to look at
            the bench set-up, not a verdict on the shaft.
        tip_gap_m: Length at the tip where the last ``EI`` value was held.
    """

    measured_hz: float
    implied_hz: float
    relative_difference: float
    tolerance: float
    consistent: bool
    tip_gap_m: float


def clamped_frequency_from_ei(
    positions_m: Sequence[float] | NDArray[np.float64],
    ei_n_m2: Sequence[float] | NDArray[np.float64],
    mass_per_length_kg_m: float,
    tip_mass_kg: float,
) -> float:
    """Return the first bending frequency, Hz, of a cantilever with a tip mass.

    Uses the finite-element model behind the flex calibration
    (``club_shaft_chain.clamped_head_frequencies``: Euler-Bernoulli beam, no axial
    load). That model takes tube sections, so each station gets the tube that has
    the given ``EI`` and mass per length; its diameters have no other meaning.

    Assumptions: perfect clamp, uniform mass per length, point tip mass without
    rotary inertia, ``EI`` linear between the stations.

    Args:
        positions_m: Stations from the clamp edge (0) to the tip, increasing.
        ei_n_m2: Positive bending stiffness at the stations.
        mass_per_length_kg_m: Mass per unit length.
        tip_mass_kg: Point mass at the last station.

    Raises:
        ContractError: On stations that do not start at zero or do not increase,
            or on a value that is not positive.
    """
    from src.shared.python.motion_matching.club_models import DRIVER
    from src.shared.python.motion_matching.club_shaft_chain import (
        clamped_head_frequencies,
    )
    from src.shared.python.physics.flexible_shaft import ShaftProperties

    where = np.asarray(positions_m, dtype=float)
    stiffness = np.asarray(ei_n_m2, dtype=float)
    if where.ndim != 1 or len(where) < 2 or where.shape != stiffness.shape:
        raise ContractError("positions and EI must be vectors of one length, >= 2")
    if where[0] != 0.0 or not np.all(np.diff(where) > 0.0):
        raise ContractError("positions must start at zero and increase")
    if not (np.all(np.isfinite(stiffness)) and np.all(stiffness > 0.0)):
        raise ContractError("EI must be finite and positive")
    area = (
        _positive(mass_per_length_kg_m, "mass_per_length") / _EQUIVALENT_DENSITY_KG_M3
    )
    # A tube of area A needs I > A**2 / (4 pi); the modulus is free, so the
    # smallest station is put at twice that bound.
    modulus = float(stiffness.min()) * 2.0 * math.pi / area**2
    sum_of_squares = 16.0 * stiffness / (modulus * area)
    difference = 4.0 * area / math.pi
    outer = np.sqrt(0.5 * (sum_of_squares + difference))
    inner = np.sqrt(0.5 * (sum_of_squares - difference))
    tube = ShaftProperties(
        length=float(where[-1]),
        outer_diameter=outer,
        wall_thickness=0.5 * (outer - inner),
        station_positions=where,
        youngs_modulus=modulus,
        density=_EQUIVALENT_DENSITY_KG_M3,
    )
    # Only the head mass of the club is read by the frequency calculation.
    tip = replace(DRIVER, head_mass_kg=_positive(tip_mass_kg, "tip_mass_kg"))
    return float(clamped_head_frequencies(tube, tip)[0])


def consistency_check(record: ShaftBenchRecord) -> BenchConsistency:
    """Compare the measured clamped frequency with the one ``EI(s)`` implies.

    Assumptions are those of :func:`clamped_frequency_from_ei`, with the shaft
    mass spread evenly over its length. A bending bench cannot reach the tip end,
    so the last value is held over a gap of at most ``MAX_TIP_GAP_FRACTION`` of the
    free length. A gap at the clamp, where the bending moment peaks, is refused.

    Raises:
        ContractError: If the declared ``EI`` span does not support the check.
    """
    _require_type(record, ShaftBenchRecord, "record")
    profile, test = record.bending_stiffness, record.clamped_frequency
    clamp, length = test.clamp_length_m, record.length.value
    if profile.span_start_m > clamp:
        raise ContractError(
            f"EI starts at {profile.span_start_m} m, beyond the clamp edge at {clamp} m"
        )
    gap = max(0.0, length - profile.span_end_m)
    if gap > MAX_TIP_GAP_FRACTION * (length - clamp):
        raise ContractError(
            f"EI is not measured over the last {gap:.3f} m of the shaft"
        )
    inner = [
        station.position_m
        for station in profile.stations
        if clamp < station.position_m < profile.span_end_m
    ]
    where = np.array([clamp, *inner, profile.span_end_m])
    stiffness = ei_at(record, where)
    if gap > 0.0:
        where = np.append(where, length)
        stiffness = np.append(stiffness, stiffness[-1])
    implied = clamped_frequency_from_ei(
        where - clamp, stiffness, record.mass.value / length, test.tip_mass_kg
    )
    measured = test.frequency.value
    difference = implied / measured - 1.0
    return BenchConsistency(
        measured_hz=measured,
        implied_hz=implied,
        relative_difference=difference,
        tolerance=CONSISTENCY_TOLERANCE,
        consistent=abs(difference) <= CONSISTENCY_TOLERANCE,
        tip_gap_m=gap,
    )


def stiffness_scale_from_bench(
    record: ShaftBenchRecord, club: ClubSpec, flex: str
) -> float:
    """Return the ``stiffness_scale`` that meets the measured clamped frequency.

    ``build_shaft_chain`` calibrates the modulus of a generic tapered tube so that
    the club meets the frequency of ``flex``, then multiplies every spring by
    ``stiffness_scale``. This function puts that same calibrated tube in the
    bench's clamp with the bench's tip mass, computes its frequency with the
    calibration's own finite-element model, and returns
    ``(measured / computed) ** 2``: stiffness goes with the frequency squared.

    Transferred from the bench: one frequency, hence one overall bending
    stiffness. NOT transferred: the shape of ``EI(s)`` (the chain keeps its generic
    taper), ``GJ``, the balance point and the damping. The frequency is that of the
    continuous tube the chain is lumped from; a chain with few links has its usual
    lumping error on top. The scale is valid only for the same ``club``, including
    its shaft mass, and the same ``flex``, because both enter the calibration.

    Args:
        record: Measured record; a synthetic example is refused.
        club: Club whose length and shaft mass per length match the bench shaft.
        flex: Flex rating later passed to ``build_shaft_chain``.

    Raises:
        PredictionValidationError: If the record is not measured.
        ContractError: If the club does not carry the bench shaft, or the flex is
            unknown.
    """
    from src.shared.python.motion_matching import club_shaft_chain as chain
    from src.shared.python.motion_matching.club_models import ClubSpec

    require_bench_evidence(record)
    _require_type(club, ClubSpec, "club")
    if flex not in chain.flex_ratings():
        raise ContractError(f"unknown flex {flex!r}; known {chain.flex_ratings()}")
    length, test = record.length.value, record.clamped_frequency
    if abs(club.length_m / length - 1.0) > LENGTH_MATCH_TOLERANCE:
        raise ContractError(
            f"club length {club.length_m} m is not the bench shaft's {length} m"
        )
    span = club.length_m - club.grip_length_m
    expected_mass = record.mass.value / length * span
    if abs(club.shaft_mass_kg / expected_mass - 1.0) > DENSITY_MATCH_TOLERANCE:
        raise ContractError(
            f"club.shaft_mass_kg covers the {span:.3f} m exposed span, so this bench "
            f"shaft needs about {expected_mass:.4f} kg, got {club.shaft_mass_kg}"
        )
    tube = chain.tube_properties(
        club, test.clamp_length_m, chain.calibrated_modulus_pa(club, flex)
    )
    on_bench = replace(club, head_mass_kg=test.tip_mass_kg)
    computed = float(chain.clamped_head_frequencies(tube, on_bench)[0])
    return (test.frequency.value / computed) ** 2
