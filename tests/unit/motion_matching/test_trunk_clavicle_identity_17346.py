"""Both trunk audits need the left and right clavicles exactly once (#17346)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from src.shared.python.motion_matching.anthropometric_geometry import (
    GIRDLE_MASS_FROM_UPPER_TRUNK,
)
from src.shared.python.motion_matching.execution.spec_builder import (
    compose_anthropometric_document,
)
from src.shared.python.motion_matching.trunk_mass_audit import audit_trunk_girdle_mass
from src.shared.python.motion_matching.trunk_volume_audit import (
    audit_trunk_girdle_volume,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def document() -> dict[str, Any]:
    return compose_anthropometric_document(
        1.80, 84.0, shoulder_girdle_mass=GIRDLE_MASS_FROM_UPPER_TRUNK
    ).document


@pytest.mark.parametrize("audit", [audit_trunk_girdle_mass, audit_trunk_girdle_volume])
@pytest.mark.parametrize(
    "case", ["duplicate", "swap", "foreign", "same_link", "misplaced"]
)
def test_equal_masses_cannot_hide_an_invalid_clavicle_pair(
    document: dict[str, Any], audit: Callable[..., object], case: str
) -> None:
    bodies = {b["name"].rsplit("/", 1)[-1]: b for b in document["bodies"]}
    left, right = bodies["HubtoLS"], bodies["HubtoRS"]
    first, second = (
        next(s for s in body["solids"] if s["name"].endswith("/clavicle"))
        for body in (left, right)
    )
    assert first["mass_kg"] == second["mass_kg"]
    if case == "duplicate":
        second["name"] = first["name"]
    elif case == "swap":
        first["name"], second["name"] = second["name"], first["name"]
    elif case == "foreign":
        second["name"] = "another_model/HubtoRS/clavicle"
    else:
        target = left if case == "same_link" else bodies["LowerTorso"]
        right["solids"].remove(second)
        second["name"] = target["name"] + "/clavicle"
        target["solids"].append(second)

    with pytest.raises(ValueError, match="clavicle"):
        audit(document)


def test_reordering_the_shoulders_preserves_both_audits(
    document: dict[str, Any],
) -> None:
    bodies = document["bodies"]
    left, right = (
        next(i for i, body in enumerate(bodies) if body["name"].endswith("/" + link))
        for link in ("HubtoLS", "HubtoRS")
    )
    original = audit_trunk_girdle_volume(document)
    bodies[left], bodies[right] = bodies[right], bodies[left]
    assert audit_trunk_girdle_mass(document).within_tolerance
    reordered = audit_trunk_girdle_volume(document)
    assert reordered.volume_m3 == original.volume_m3
    assert reordered.union_volume_m3 == original.union_volume_m3
    for pair, overlap in original.overlap_m3.items():
        assert reordered.overlap_between(*pair) == overlap
