"""#15279 slice 1: trunk and shoulder-girdle mass audit against de Leva.

The acceptance asks for an audit of the trunk and shoulder-girdle bodies and a
test that fails when their summed mass differs from the anthropometric table's
trunk share (which already contains the shoulder girdle) by more than a set
tolerance. Analytic de Leva masses only; no visual mesh is integrated.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.anthropometric_geometry import (
    GIRDLE_MASS_ADDED,
    GIRDLE_MASS_FROM_UPPER_TRUNK,
)
from src.shared.python.motion_matching.anthropometry import segment_parameters
from src.shared.python.motion_matching.execution import spec_builder
from src.shared.python.motion_matching.trunk_mass_audit import (
    DEFAULT_TOLERANCE_KG,
    TRUNK_SEGMENTS,
    TrunkGirdleMassAudit,
    audit_trunk_girdle_mass,
)

pytestmark = pytest.mark.unit

STATURE_M = 1.80
MASS_KG = 84.0
#: Setting: float comparison slack for masses that must be equal (kg).
MASS_EQUAL_ABS_KG = 1e-9
#: Setting: loosened tolerance used to show the tolerance is honoured (kg).
LOOSE_MARGIN_KG = 1e-6
#: Setting: tolerance and offsets for the boundary test (kg).
BOUNDARY_TOLERANCE_KG = 0.05
BOUNDARY_INSIDE_FRACTION = 0.5
BOUNDARY_OUTSIDE_FACTOR = 2.0
SPECS = Path(__file__).resolve().parents[3] / "docs/development/full_body_models"
#: Committed anthropometric reference specs (all still on the default rule).
REFERENCE_SPECS = (
    "full_body_spec_anthro_driver.json",
    "full_body_spec_anthro_driver_capture.json",
    "full_body_spec_anthro_driver_v2.json",
    "full_body_spec_anthro_iron7.json",
)


def _compose(rule: str = GIRDLE_MASS_ADDED) -> dict[str, Any]:
    built = spec_builder.compose_anthropometric_document(
        STATURE_M, MASS_KG, shoulder_girdle_mass=rule
    )
    return built.document


def _solids(document: dict[str, Any], suffix: str) -> list[float]:
    return [
        s["mass_kg"]
        for b in document["bodies"]
        for s in b["solids"]
        if s["name"].endswith("/" + suffix)
    ]


def _table_trunk_kg() -> float:
    return sum(
        segment_parameters(STATURE_M, MASS_KG, seg).mass_kg for seg in TRUNK_SEGMENTS
    )


def test_the_shared_rule_matches_the_table_trunk_share() -> None:
    audit = audit_trunk_girdle_mass(_compose(GIRDLE_MASS_FROM_UPPER_TRUNK))
    assert isinstance(audit, TrunkGirdleMassAudit)
    assert audit.rule == GIRDLE_MASS_FROM_UPPER_TRUNK
    assert audit.table_trunk_mass_kg == pytest.approx(_table_trunk_kg())
    assert abs(audit.excess_kg) <= DEFAULT_TOLERANCE_KG
    assert audit.within_tolerance


def test_the_default_added_rule_is_flagged_by_exactly_the_girdle_mass() -> None:
    """The committed default counts the girdle twice; the audit must say so."""
    document = _compose()
    audit = audit_trunk_girdle_mass(document)
    girdle = sum(_solids(document, "clavicle"))
    assert audit.rule == GIRDLE_MASS_ADDED
    assert girdle > DEFAULT_TOLERANCE_KG
    assert audit.excess_kg == pytest.approx(girdle, abs=MASS_EQUAL_ABS_KG)
    assert audit.double_counted_kg == pytest.approx(girdle, abs=MASS_EQUAL_ABS_KG)
    assert not audit.within_tolerance


def test_every_trunk_and_girdle_body_is_listed_with_its_mass() -> None:
    document = _compose(GIRDLE_MASS_FROM_UPPER_TRUNK)
    audit = audit_trunk_girdle_mass(document)
    expected = {
        "pelvis": sum(_solids(document, "pelvis")),
        "middle_trunk": sum(_solids(document, "middle_trunk")),
        "upper_trunk": sum(_solids(document, "upper_trunk")),
        "clavicle": sum(_solids(document, "clavicle")),
    }
    assert audit.segment_mass_kg == pytest.approx(expected)
    assert audit.anatomical_mass_kg == pytest.approx(sum(expected.values()))


@pytest.mark.parametrize("name", REFERENCE_SPECS)
def test_committed_reference_specs_report_their_rule_and_double_count(
    name: str,
) -> None:
    """Which committed spec uses which rule, and what it double-counts.

    Every committed anthropometric spec is on the added rule, so the audit
    flags exactly its clavicle mass. Flipping the default changes inertia and
    dynamics and is an owner decision with a refit (#15279), so this pins the
    measured state rather than hiding it inside a tolerance.
    """
    document = json.loads((SPECS / name).read_text(encoding="utf-8"))
    audit = audit_trunk_girdle_mass(document)
    assert audit.rule == GIRDLE_MASS_ADDED
    girdle = sum(_solids(document, "clavicle"))
    assert audit.excess_kg == pytest.approx(girdle, abs=MASS_EQUAL_ABS_KG)
    assert not audit.within_tolerance


def test_the_joint_carrier_is_reported_apart_from_the_anatomy() -> None:
    """The L5/S1 carrier solid is a modelling device, not de Leva mass."""
    document = _compose(GIRDLE_MASS_FROM_UPPER_TRUNK)
    audit = audit_trunk_girdle_mass(document)
    assert audit.carrier_mass_kg == pytest.approx(sum(_solids(document, "joint")))
    assert audit.carrier_mass_kg > 0.0
    assert "joint" not in audit.segment_mass_kg


def test_the_tolerance_is_a_setting() -> None:
    document = _compose()
    girdle = sum(_solids(document, "clavicle"))
    loose = audit_trunk_girdle_mass(document, tolerance_kg=girdle + LOOSE_MARGIN_KG)
    assert loose.within_tolerance
    assert loose.tolerance_kg == girdle + LOOSE_MARGIN_KG


def _shift_upper_trunk(document: dict[str, Any], delta_kg: float) -> dict[str, Any]:
    shifted = copy.deepcopy(document)
    for body in shifted["bodies"]:
        for solid in body["solids"]:
            if solid["name"].endswith("/upper_trunk"):
                solid["mass_kg"] += delta_kg
    return shifted


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["heavier", "lighter"])
def test_summed_mass_outside_the_tolerance_fails_and_inside_passes(
    sign: float,
) -> None:
    """The verdict flips exactly at the tolerance, in either direction."""
    base = _compose(GIRDLE_MASS_FROM_UPPER_TRUNK)
    inside = _shift_upper_trunk(
        base, sign * BOUNDARY_INSIDE_FRACTION * BOUNDARY_TOLERANCE_KG
    )
    outside = _shift_upper_trunk(
        base, sign * BOUNDARY_OUTSIDE_FACTOR * BOUNDARY_TOLERANCE_KG
    )
    assert audit_trunk_girdle_mass(
        inside, tolerance_kg=BOUNDARY_TOLERANCE_KG
    ).within_tolerance
    assert not audit_trunk_girdle_mass(
        outside, tolerance_kg=BOUNDARY_TOLERANCE_KG
    ).within_tolerance


def test_report_lists_masses_table_and_verdict() -> None:
    text = audit_trunk_girdle_mass(_compose()).report()
    for needle in ("upper_trunk", "clavicle", "de Leva", "excess", "FAIL"):
        assert needle in text


@pytest.mark.parametrize(
    ("mutate", "error", "match"),
    [
        (lambda d: d["subject"].pop("stature_m"), ValueError, "stature_m"),
        (lambda d: d["subject"].update(mass_kg=-1.0), ValueError, "mass_kg"),
        (
            lambda d: d["subject"].update(shoulder_girdle_mass="from_head"),
            ValueError,
            "shoulder_girdle_mass",
        ),
        (lambda d: d.pop("bodies"), ValueError, "bodies"),
    ],
)
def test_malformed_documents_are_refused(mutate: Any, error: type, match: str) -> None:
    document = copy.deepcopy(_compose())
    mutate(document)
    with pytest.raises(error, match=match):
        audit_trunk_girdle_mass(document)


def test_a_missing_trunk_solid_is_named() -> None:
    document = copy.deepcopy(_compose())
    for body in document["bodies"]:
        body["solids"] = [
            s for s in body["solids"] if not s["name"].endswith("/upper_trunk")
        ]
    with pytest.raises(ValueError, match="upper_trunk"):
        audit_trunk_girdle_mass(document)


def test_bad_arguments_are_refused() -> None:
    with pytest.raises(TypeError, match="mapping"):
        audit_trunk_girdle_mass([])  # type: ignore[arg-type]
    for bad in (-1e-3, math.nan, math.inf):
        with pytest.raises(ValueError, match="tolerance_kg"):
            audit_trunk_girdle_mass(_compose(), tolerance_kg=bad)


#: Setting: an int too large to convert to a float (OverflowError on float()).
HUGE_INT = 10**400
#: Non-real or non-finite solid masses that must be refused, not coerced.
BAD_SOLID_MASSES = (True, False, "1.0", None, HUGE_INT, math.nan, -1.0)


def _short_id(value: Any) -> str:
    return "huge_int" if value is HUGE_INT else repr(value)


@pytest.mark.parametrize("bad", BAD_SOLID_MASSES, ids=_short_id)
def test_a_non_real_solid_mass_is_refused_without_coercion(bad: Any) -> None:
    document = copy.deepcopy(_compose())
    for body in document["bodies"]:
        for solid in body["solids"]:
            if solid["name"].endswith("/upper_trunk"):
                solid["mass_kg"] = bad
    with pytest.raises(ValueError, match="upper_trunk"):
        audit_trunk_girdle_mass(document)


@pytest.mark.parametrize("bad", (True, False, HUGE_INT, "0.05"), ids=_short_id)
def test_a_non_real_tolerance_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="tolerance_kg"):
        audit_trunk_girdle_mass(_compose(), tolerance_kg=bad)


def test_a_huge_int_subject_value_raises_value_error() -> None:
    document = copy.deepcopy(_compose())
    document["subject"]["mass_kg"] = HUGE_INT
    with pytest.raises(ValueError, match="mass_kg"):
        audit_trunk_girdle_mass(document)


def test_shifting_mass_between_shoulders_changes_only_the_breakdown() -> None:
    """The same combined mass can hide two different shoulder loads (#17349)."""
    document = _compose(GIRDLE_MASS_FROM_UPPER_TRUNK)
    original = audit_trunk_girdle_mass(document)
    shifts = {"HubtoLS/clavicle": 0.1, "HubtoRS/clavicle": -0.1}
    expected = {}
    for body in document["bodies"]:
        for solid in body["solids"]:
            key = solid["name"].split("/", 1)[-1]
            if key in shifts:
                solid["mass_kg"] += shifts[key]
                expected[key] = solid["mass_kg"]
    assert expected.keys() == shifts.keys()
    document["bodies"].reverse()
    changed = audit_trunk_girdle_mass(document)
    assert changed.report() != original.report()
    for key, mass in expected.items():
        assert changed.solid_mass_kg[key] == mass
        assert f"{key}: {mass:.4f} kg" in changed.report()
    assert changed.segment_mass_kg == pytest.approx(original.segment_mass_kg)
    assert changed.anatomical_mass_kg == pytest.approx(original.anatomical_mass_kg)
    assert changed.within_tolerance and original.within_tolerance


@pytest.mark.parametrize("name", REFERENCE_SPECS)
def test_mass_and_volume_use_the_same_anatomical_keys(name: str) -> None:
    from src.shared.python.motion_matching.trunk_volume_audit import (
        audit_trunk_girdle_volume,
    )

    document = json.loads((SPECS / name).read_text(encoding="utf-8"))
    audit = audit_trunk_girdle_mass(document)
    volumes = audit_trunk_girdle_volume(document).volume_m3
    assert audit.solid_mass_kg.keys() == volumes.keys()
    assert sum(audit.solid_mass_kg.values()) == pytest.approx(audit.anatomical_mass_kg)
    assert not audit.within_tolerance


def test_a_duplicate_shoulder_key_cannot_overwrite_a_mass() -> None:
    document = _compose()
    right = next(b for b in document["bodies"] if b["name"].endswith("/HubtoRS"))
    right["name"] = "other/HubtoLS"
    with pytest.raises(ValueError, match="clavicle"):
        audit_trunk_girdle_mass(document)


@pytest.mark.parametrize("name", [None, 12, "", "model/"])
def test_an_anatomical_solid_needs_a_named_body(name: object) -> None:
    document = _compose()
    body = next(b for b in document["bodies"] if b["name"].endswith("/LowerTorso"))
    body["name"] = name
    with pytest.raises(ValueError, match="body name"):
        audit_trunk_girdle_mass(document)
