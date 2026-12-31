"""Shaft bench record, its refusals and its bridge to the shaft model (#17186).

Every number here is a unit-test fixture chosen so that the answer is known in
closed form. None of them is a measurement of a shaft.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.optimize import brentq

from src.shared.python.motion_matching import club_shaft_chain as chain
from src.shared.python.motion_matching.club_models import DRIVER
from src.shared.python.prediction_validation.bench_record import (
    BENCH_RECORD_SCHEMA_NAME,
    CONSISTENCY_TOLERANCE,
    MIN_BENCH_REPEATS,
    ShaftBenchRecord,
    clamped_frequency_from_ei,
    consistency_check,
    ei_at,
    load_bench_record,
    require_bench_evidence,
    stiffness_scale_from_bench,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
)
from src.shared.python.prediction_validation.schema_validation import (
    load_schema,
    validate_document,
)

pytestmark = pytest.mark.unit

LENGTH, CLAMP, MASS, TIP_MASS, EI = 1.1, 0.1, 0.066, 0.2, 40.0
Edit = Callable[[dict[str, Any]], object]


def exact_frequency(ei: float, length: float, mass: float, tip_mass: float) -> float:
    """First frequency, Hz, of a uniform cantilever with a point tip mass."""
    ratio = tip_mass / mass

    def characteristic(b: float) -> float:
        return (
            1.0
            + math.cos(b) * math.cosh(b)
            + ratio * b * (math.cos(b) * math.sinh(b) - math.sin(b) * math.cosh(b))
        )

    root = brentq(characteristic, 1e-3, 1.9)
    return root**2 / (2.0 * math.pi) * math.sqrt(ei / (mass * length**3))


def quantity(value: float, unit: str, **changes: Any) -> dict[str, Any]:
    procedure = {
        "instrument": "unit-test fixture",
        "calibration_date": "2026-12-01",
        "method": "unit-test fixture",
        "repeats": 3,
        "remounted_between_repeats": True,
    }
    return {
        "value": value,
        "unit": unit,
        "repeat_sd": 0.001 * value,
        "standard_uncertainty": 0.002 * value,
        "procedure": procedure,
    } | changes


def profile(
    values: dict[float, float], start: float | None = None, end: float | None = None
) -> dict[str, Any]:
    return {
        "unit": "N m^2",
        "span_start_m": min(values) if start is None else start,
        "span_end_m": max(values) if end is None else end,
        "test_span_m": 0.15,
        "stations": [
            {
                "position_m": position,
                "value": value,
                "repeat_sd": 0.0,
                "standard_uncertainty": 0.01 * value,
            }
            for position, value in values.items()
        ],
        "procedure": quantity(1.0, "m")["procedure"],
    }


def document(*edits: Edit) -> dict[str, Any]:
    """Return a uniform fixture shaft, with ``edits`` applied, as a document."""
    free = LENGTH - CLAMP
    frequency = exact_frequency(EI, free, MASS * free / LENGTH, TIP_MASS)
    result: dict[str, Any] = {
        "schema": "ud-shaft-bench-record/v1",
        "shaft_id": "fixture-shaft",
        "description": "Uniform beam of a unit test",
        "trim_state": "uncut",
        "bending_plane": "single plane",
        "length": quantity(LENGTH, "m"),
        "mass": quantity(MASS, "kg"),
        "balance_point": quantity(LENGTH / 2.0, "m"),
        "clamped_frequency": {
            "frequency": quantity(frequency, "Hz"),
            "clamp_length_m": CLAMP,
            "tip_mass_kg": TIP_MASS,
        },
        "bending_stiffness": profile({CLAMP: EI, 0.6: EI, LENGTH: EI}),
        "torsional_stiffness": {
            "stiffness": quantity(20.0, "N m^2"),
            "gauge_length_m": 0.9,
        },
        "measured_on": "2026-12-02",
        "operator": "unit test",
        "raw_data_reference": "none, unit test",
        "raw_data_sha256": "ab" * 32,
        "measured": True,
    }
    result = copy.deepcopy(result)  # the fixtures share nested procedures
    for edit in edits:
        edit(result)
    return result


def at(*path: Any, value: Any) -> Edit:
    def edit(target: Any) -> None:
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return edit


def without(*path: Any) -> Edit:
    def edit(target: Any) -> None:
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return edit


def record(*edits: Edit) -> ShaftBenchRecord:
    return ShaftBenchRecord.from_dict(document(*edits))


def synthetic() -> ShaftBenchRecord:
    source = record()
    names = {item.name for item in fields(source)} - {"measured", "raw_data_sha256"}
    return ShaftBenchRecord.synthetic_example(
        **{name: getattr(source, name) for name in names}
    )


# --- refusals ---------------------------------------------------------------

STATIONS = ("bending_stiffness", "stations")
#: Refused by the record rules and by the JSON schema.
SHARED_REFUSALS = {
    "imperial length": at("length", "unit", value="in"),
    "frequency in cpm": at("clamped_frequency", "frequency", "unit", value="cpm"),
    "stiffness unit": at("bending_stiffness", "unit", value="lb in^2"),
    "torsion unit": at("torsional_stiffness", "stiffness", "unit", value="N m"),
    "missing unit": without("mass", "unit"),
    "zero mass": at("mass", "value", value=0.0),
    "negative stiffness": at(*STATIONS, 1, "value", value=-1.0),
    "zero tip mass": at("clamped_frequency", "tip_mass_kg", value=0.0),
    "text number": at("mass", "value", value="<measured value>"),
    "infinite length": at("length", "value", value=math.inf),
    "nan stiffness": at(*STATIONS, 0, "value", value=math.nan),
    "negative position": at(*STATIONS, 0, "position_m", value=-0.1),
    "two repeats": at("mass", "procedure", "repeats", value=2),
    "two torsion repeats": at(
        "torsional_stiffness", "stiffness", "procedure", "repeats", value=2
    ),
    "two frequency repeats": at(
        "clamped_frequency", "frequency", "procedure", "repeats", value=2
    ),
    "not remounted": at(
        "bending_stiffness", "procedure", "remounted_between_repeats", value=False
    ),
    "unknown key": at("swing_weight", value="D2"),
    "unknown nested key": at("mass", "comment", value="x"),
    "wrong schema": at("schema", value="ud-shaft-bench-record/v2"),
    "no raw data digest": at("raw_data_sha256", value=None),
    "no calibration date": at("mass", "procedure", "calibration_date", value=" "),
    "unlabelled unmeasured record": at("measured", value=False),
    "one station": at(*STATIONS, value=document()["bending_stiffness"]["stations"][:1]),
}
#: Relations between values, which only the record rules can check.
RECORD_REFUSALS = {
    "repeated position": at(*STATIONS, 1, "position_m", value=CLAMP),
    "decreasing position": at(*STATIONS, 1, "position_m", value=0.05),
    "station past the tip": at(*STATIONS, 2, "position_m", value=LENGTH + 0.01),
    "span not covered": at("bending_stiffness", "span_start_m", value=0.05),
    "balance point past the tip": at("balance_point", "value", value=LENGTH + 0.1),
    "clamp longer than shaft": at("clamped_frequency", "clamp_length_m", value=1.2),
    "gauge longer than shaft": at("torsional_stiffness", "gauge_length_m", value=1.2),
    "uncertainty below the scatter": at("mass", "standard_uncertainty", value=1e-9),
    "synthetic as measured": at("description", value="Synthetic example shaft"),
    "synthetic instrument": at("mass", "procedure", "instrument", value="SYNTHETIC"),
    "placeholder left": at("operator", value="<name>"),
}


@pytest.mark.parametrize("edit", SHARED_REFUSALS.values(), ids=SHARED_REFUSALS)
def test_invalid_document_is_refused_twice(edit: Edit) -> None:
    with pytest.raises(ContractError):
        record(edit)
    pytest.importorskip("jsonschema")
    with pytest.raises(ContractError):
        validate_document(BENCH_RECORD_SCHEMA_NAME, document(edit))


@pytest.mark.parametrize("edit", RECORD_REFUSALS.values(), ids=RECORD_REFUSALS)
def test_inconsistent_values_are_refused(edit: Edit) -> None:
    with pytest.raises(ContractError):
        record(edit)


def test_repeat_minimum_is_the_one_of_the_deferral_record() -> None:
    planning = Path(__file__).resolve().parents[3] / "docs/development/planning"
    text = " ".join((planning / "DV-17186.md").read_text(encoding="utf-8").split())
    assert "repeated at least three times with the shaft removed and remounted" in text
    assert MIN_BENCH_REPEATS == 3


def test_synthetic_example_is_labelled_and_never_evidence() -> None:
    example = synthetic()
    assert not example.measured and example.raw_data_sha256 is None
    assert example.description.startswith("SYNTHETIC EXAMPLE")
    with pytest.raises(PredictionValidationError, match="not bench evidence"):
        require_bench_evidence(example)
    with pytest.raises(PredictionValidationError, match="not bench evidence"):
        stiffness_scale_from_bench(example, DRIVER, "Stiff")
    with pytest.raises(ContractError, match="not measured"):
        replace(example, measured=True, raw_data_sha256="ab" * 32)
    with pytest.raises(ContractError, match="fixes"):
        ShaftBenchRecord.synthetic_example(measured=True)
    assert require_bench_evidence(record()) == record()


# --- round trip and schema --------------------------------------------------


def test_round_trip_digest_and_schema(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    torsion_profile = at("torsional_stiffness", value=profile({0.1: 20.0, 1.0: 9.0}))
    for item in (record(), record(torsion_profile), synthetic()):
        text = json.dumps(item.to_dict())
        path = tmp_path / "record.json"
        path.write_text(text, encoding="utf-8")
        assert load_bench_record(path) == item
        assert ShaftBenchRecord.from_dict(json.loads(text)).digest() == item.digest()
    changed = record(at("operator", value="somebody else"))
    assert changed.digest() != record().digest()


def test_unreadable_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ContractError, match="not a JSON document"):
        load_bench_record(path)


def test_schema_is_closed_draft_2020_12() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = load_schema(BENCH_RECORD_SCHEMA_NAME)
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["additionalProperties"] is False
    assert schema["$id"].endswith(f"/{BENCH_RECORD_SCHEMA_NAME}.json")


def test_documented_template_has_the_record_keys_and_no_numbers() -> None:
    """The guide's template lists every key and cannot pass as a record."""
    root = Path(__file__).resolve().parents[3]
    guide = root / "docs/prediction_validation/shaft_bench_record.md"
    block = guide.read_text(encoding="utf-8").split("```json\n")[1].split("```")[0]
    template = json.loads(block)

    def shape(node: Any) -> Any:
        if isinstance(node, dict):
            return {key: shape(value) for key, value in node.items()}
        return [shape(node[0])] if isinstance(node, list) else None

    def leaves(node: Any) -> list[Any]:
        if isinstance(node, dict | list):
            children = node.values() if isinstance(node, dict) else node
            return [leaf for child in children for leaf in leaves(child)]
        return [node]

    assert shape(template) == shape(document())
    assert not [x for x in leaves(template) if not isinstance(x, str | bool)]
    with pytest.raises(ContractError):
        ShaftBenchRecord.from_dict(template)


# --- interpolation ----------------------------------------------------------


def test_ei_is_piecewise_linear_inside_the_span() -> None:
    item = record(at("bending_stiffness", value=profile({0.1: 60.0, 0.5: 40.0, 1: 20})))
    assert ei_at(item, [0.1, 0.3, 0.5, 0.75, 1.0]) == pytest.approx(
        [60.0, 50.0, 40.0, 30.0, 20.0]
    )


@pytest.mark.parametrize("position", [0.19, 0.91, math.nan, math.inf])
def test_ei_extrapolation_is_refused(position: float) -> None:
    """The declared span rules, also where stations lie beyond it."""
    narrow = profile({0.1: 60.0, 1.0: 20.0}, start=0.2, end=0.9)
    with pytest.raises(ContractError, match="extrapolation"):
        ei_at(record(at("bending_stiffness", value=narrow)), [0.5, position])


# --- consistency ------------------------------------------------------------


def test_frequency_matches_the_uniform_cantilever() -> None:
    """First mode coefficient 1.8751 without a tip mass (1e-9 kg here)."""
    ei, length, density = 40.0, 1.0, 0.06
    expected = 1.8751040687**2 / (2.0 * math.pi) * math.sqrt(ei / (density * length**4))
    where = np.linspace(0.0, length, 5)
    found = clamped_frequency_from_ei(where, np.full(5, ei), density, 1e-9)
    assert found == pytest.approx(expected, rel=1e-6)


def test_frequency_matches_the_tip_mass_solution() -> None:
    expected = exact_frequency(EI, 1.0, 0.06, TIP_MASS)
    found = clamped_frequency_from_ei([0.0, 1.0], [EI, EI], 0.06, TIP_MASS)
    assert found == pytest.approx(expected, rel=1e-6)


def test_frequency_follows_a_varying_profile() -> None:
    """A heavy tip mass makes the static tip compliance the exact reference.

    The compliance of a linear ``EI`` is integrated numerically here. The
    neglected shaft mass is 1e-6 of the tip mass.
    """
    s = np.linspace(0.0, 1.0, 20001)
    compliance = np.trapezoid((1.0 - s) ** 2 / (60.0 - 40.0 * s), s)
    expected = math.sqrt(1.0 / (compliance * 1.0)) / (2.0 * math.pi)
    found = clamped_frequency_from_ei([0.0, 1.0], [60.0, 20.0], 1e-6, 1.0)
    assert found == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize(
    ("positions", "stiffness"),
    [([0.0], [1.0]), ([0.1, 1.0], [1.0, 1.0]), ([0.0, 0.0], [1.0, 1.0])],
)
def test_frequency_refuses_bad_stations(
    positions: list[float], stiffness: list[float]
) -> None:
    with pytest.raises(ContractError):
        clamped_frequency_from_ei(positions, stiffness, 0.06, 0.2)
    with pytest.raises(ContractError):
        clamped_frequency_from_ei([0.0, 1.0], [1.0, 0.0], 0.06, 0.2)


def test_consistent_record_is_reported_as_such() -> None:
    result = consistency_check(record())
    assert result.consistent and result.tip_gap_m == 0.0
    assert result.relative_difference == pytest.approx(0.0, abs=1e-6)
    assert result.tolerance == CONSISTENCY_TOLERANCE


def test_inconsistent_frequency_is_flagged_not_refused() -> None:
    frequency = document()["clamped_frequency"]["frequency"]["value"]
    item = record(at("clamped_frequency", "frequency", "value", value=frequency / 1.2))
    result = consistency_check(item)
    assert not result.consistent
    assert result.relative_difference == pytest.approx(0.2, abs=1e-5)


def test_unmeasured_ends_are_bounded() -> None:
    held = consistency_check(
        record(at("bending_stiffness", value=profile({CLAMP: EI, 0.95: EI})))
    )
    assert held.consistent and held.tip_gap_m == pytest.approx(0.15)
    for start, end, reason in ((CLAMP, 0.85, "last"), (0.15, LENGTH, "clamp edge")):
        item = record(at("bending_stiffness", value=profile({start: EI, end: EI})))
        with pytest.raises(ContractError, match=reason):
            consistency_check(item)


# --- bridge to the existing chain -------------------------------------------


def driver_record(scale: float) -> ShaftBenchRecord:
    """Fixture whose frequency is the model's own at ``scale`` times its EI."""
    clamp, tip_mass = chain.CPM_CLAMP_M, DRIVER.head_mass_kg
    span = DRIVER.length_m - DRIVER.grip_length_m
    frequency = chain.flex_frequency_hz("Stiff") * math.sqrt(scale)
    return record(
        at("length", value=quantity(DRIVER.length_m, "m")),
        at("mass", value=quantity(DRIVER.shaft_mass_kg / span * DRIVER.length_m, "kg")),
        at("clamped_frequency", "frequency", value=quantity(frequency, "Hz")),
        at("clamped_frequency", "clamp_length_m", value=clamp),
        at("clamped_frequency", "tip_mass_kg", value=tip_mass),
    )


@pytest.mark.parametrize("scale", [0.8, 1.0, 1.3])
def test_scale_recovers_a_known_multiple(scale: float) -> None:
    """In the rating's own set-up the rated frequency means a scale of one."""
    pytest.importorskip("mujoco")
    found = stiffness_scale_from_bench(driver_record(scale), DRIVER, "Stiff")
    # The eigenvalue solver rounds at 1e-8 between two moduli.
    assert found == pytest.approx(scale, rel=1e-6)


def test_scaled_chain_vibrates_at_the_bench_frequency() -> None:
    """The built chain, not only the formula, meets a bench frequency.

    The bench clamp is put at the chain's own clamp, the grip end. The chain's
    static tip compliance plus the tip mass gives its frequency by Rayleigh's
    method with a massless shaft; the continuous tube with the same scale is
    treated alike, so only the lumping error (below 1 percent at 32 links) is
    left between them.
    """
    pytest.importorskip("mujoco")
    grip = DRIVER.grip_length_m
    item = driver_record(1.0)
    base = item.clamped_frequency
    item = replace(
        item,
        clamped_frequency=replace(
            base,
            clamp_length_m=grip,
            tip_mass_kg=DRIVER.head_mass_kg,
            frequency=replace(base.frequency, value=6.0),
        ),
    )
    scale = stiffness_scale_from_bench(item, DRIVER, "Stiff")
    built = chain.build_shaft_chain(DRIVER, 32, flex="Stiff", stiffness_scale=scale)
    arms = built.span_m - np.array(built.joint_s_m)
    compliance = float(np.sum(arms**2 / np.array(built.bend_stiffness)))
    # A uniform cantilever adds 33/140 of its own mass to the tip mass.
    mass = DRIVER.head_mass_kg + 33.0 / 140.0 * DRIVER.shaft_mass_kg
    frequency = math.sqrt(1.0 / (compliance * mass)) / (2.0 * math.pi)
    assert frequency == pytest.approx(6.0, rel=0.01)


def test_scale_refuses_another_club_or_flex() -> None:
    pytest.importorskip("mujoco")
    item = driver_record(1.0)
    with pytest.raises(ContractError, match="length"):
        stiffness_scale_from_bench(item, replace(DRIVER, length_m=1.1), "Stiff")
    with pytest.raises(ContractError, match="exposed span"):
        stiffness_scale_from_bench(item, replace(DRIVER, shaft_mass_kg=0.09), "Stiff")
    with pytest.raises(ContractError, match="flex"):
        stiffness_scale_from_bench(item, DRIVER, "Extra Whippy")
