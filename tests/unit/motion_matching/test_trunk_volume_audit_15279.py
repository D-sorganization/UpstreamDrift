"""#15279: volume of each trunk and girdle body and the overlap between them.

The audit works on the analytic primitives the spec declares (ellipsoids and
clavicle capsules) in one common zero-pose frame; no visual mesh is integrated.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.shared.python.motion_matching import trunk_volume_audit as volume
from src.shared.python.motion_matching.full_body_v2 import LUMBAR_BODY, trunk_bodies
from src.shared.python.motion_matching.trunk_mass_audit import audit_trunk_girdle_mass
from src.shared.python.motion_matching.trunk_volume_audit import (
    DEFAULT_GRID_SPACING_M,
    MAX_QUADRATURE_RELATIVE_ERROR,
    audit_trunk_girdle_volume,
)

pytestmark = pytest.mark.unit

SPEC = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
)
PELVIS, MIDDLE, UPPER = (
    "LowerTorso/pelvis",
    "COMRod/middle_trunk",
    "COMRod/upper_trunk",
)
CLAVICLES = ("HubtoLS/clavicle", "HubtoRS/clavicle")
#: Settings of the two-sphere case, whose overlap has a closed form.
SPHERE_RADIUS_M = 0.12
SPHERE_OFFSET_M = 0.10
#: Setting: a lift that takes the trunk clear of the pelvis.
CLEAR_LIFT_M = 1.0


@pytest.fixture
def document() -> dict[str, Any]:
    return json.loads(SPEC.read_text(encoding="utf-8"))


def _shape(document: dict[str, Any], suffix: str) -> dict[str, Any]:
    shapes = document["visual_hints"]["shapes"]
    return next(v for k, v in shapes.items() if k.endswith("/" + suffix))


def test_every_body_is_listed_with_its_analytic_volume(
    document: dict[str, Any],
) -> None:
    audit = audit_trunk_girdle_volume(document)
    assert set(audit.volume_m3) == {PELVIS, MIDDLE, UPPER, *CLAVICLES}
    a, b, c = _shape(document, "pelvis")["half_size_m"]
    assert audit.volume_m3[PELVIS] == pytest.approx(4.0 / 3.0 * math.pi * a * b * c)
    left, right = (audit.volume_m3[name] for name in CLAVICLES)
    assert left == pytest.approx(right)


def test_migrated_middle_trunk_keeps_its_label_but_uses_the_lumbar_frame() -> None:
    spec = SPEC.with_name("full_body_spec_anthro_driver_v2.json")
    document = json.loads(spec.read_text(encoding="utf-8"))
    roles = trunk_bodies(document)
    bodies = {b["name"]: b for b in document["bodies"]}
    lumbar, thorax = bodies[roles["lumbar"]], bodies[roles["thorax"]]
    middle = next(s for s in lumbar["solids"] if s["name"].endswith("/middle_trunk"))
    assert middle["name"] == thorax["name"] + "/middle_trunk"
    key = f"{LUMBAR_BODY}/middle_trunk"
    assert key in audit_trunk_girdle_volume(document).volume_m3
    assert key in audit_trunk_girdle_mass(document).solid_mass_kg

    lumbar["solids"].remove(middle)
    thorax["solids"].append(middle)
    with pytest.raises(ValueError, match="middle_trunk"):
        audit_trunk_girdle_mass(document)
    with pytest.raises(ValueError, match="middle_trunk"):
        audit_trunk_girdle_volume(document)


def test_neighbours_overlap_and_the_pelvis_clears_the_upper_trunk(
    document: dict[str, Any],
) -> None:
    audit = audit_trunk_girdle_volume(document)
    assert audit.overlap_between(PELVIS, MIDDLE) > 0.0
    assert audit.overlap_between(MIDDLE, UPPER) > 0.0
    assert audit.overlap_between(PELVIS, UPPER) == 0.0
    for clavicle in CLAVICLES:
        assert 0.0 < audit.overlap_between(clavicle, UPPER) < audit.volume_m3[clavicle]


def test_the_union_removes_the_volume_counted_more_than_once(
    document: dict[str, Any],
) -> None:
    audit = audit_trunk_girdle_volume(document)
    total = sum(audit.volume_m3.values())
    assert max(audit.volume_m3.values()) < audit.union_volume_m3 < total
    assert audit.repeated_volume_m3 == pytest.approx(total - audit.union_volume_m3)
    assert 0.0 < audit.repeated_volume_m3 <= sum(audit.overlap_m3.values())


def test_sphere_overlap_matches_the_closed_form(document: dict[str, Any]) -> None:
    r, d = SPHERE_RADIUS_M, SPHERE_OFFSET_M
    for suffix, height in (("middle_trunk", 0.0), ("upper_trunk", d)):
        _shape(document, suffix).update(
            half_size_m=[r, r, r], center_m=[0.0, 0.0, height]
        )
    lens = math.pi * (4.0 * r + d) * (2.0 * r - d) ** 2 / 12.0
    audit = audit_trunk_girdle_volume(document)
    assert audit.overlap_between(MIDDLE, UPPER) == pytest.approx(
        lens, rel=MAX_QUADRATURE_RELATIVE_ERROR
    )


def test_overlap_uses_the_joint_placements_not_raw_body_frames(
    document: dict[str, Any],
) -> None:
    """Hint centres live in body frames, so the joint chain must be composed."""
    joint = next(
        j for j in document["joints"] if j["child"].endswith("/UpperTorsoBase")
    )
    joint["parent_to_base"][2][3] += CLEAR_LIFT_M
    audit = audit_trunk_girdle_volume(document)
    assert audit.overlap_between(PELVIS, MIDDLE) == 0.0
    assert audit.overlap_between(MIDDLE, UPPER) > 0.0


def test_the_grid_is_a_setting_and_a_coarse_one_is_refused(
    document: dict[str, Any],
) -> None:
    audit = audit_trunk_girdle_volume(document)
    assert audit.grid_spacing_m == DEFAULT_GRID_SPACING_M
    assert audit.quadrature_relative_error <= MAX_QUADRATURE_RELATIVE_ERROR
    with pytest.raises(ValueError, match="grid_spacing_m"):
        audit_trunk_girdle_volume(document, grid_spacing_m=SPHERE_RADIUS_M)


@pytest.mark.parametrize("bad", [0.0, -0.01, math.nan, math.inf, True, "0.01", 1e-9])
def test_a_bad_grid_spacing_is_refused(document: dict[str, Any], bad: Any) -> None:
    with pytest.raises(ValueError, match="grid_spacing_m"):
        audit_trunk_girdle_volume(document, grid_spacing_m=bad)


def test_a_body_without_declared_geometry_is_named(document: dict[str, Any]) -> None:
    broken = copy.deepcopy(document)
    shapes = broken["visual_hints"]["shapes"]
    del shapes[next(k for k in shapes if k.endswith("/upper_trunk"))]
    with pytest.raises(ValueError, match="upper_trunk"):
        audit_trunk_girdle_volume(broken)
    with pytest.raises(TypeError, match="mapping"):
        audit_trunk_girdle_volume([])  # type: ignore[arg-type]


def test_report_lists_volumes_overlaps_and_the_union(document: dict[str, Any]) -> None:
    text = audit_trunk_girdle_volume(document).report()
    for needle in (UPPER, f"{MIDDLE} & {UPPER}", "union", "more than once"):
        assert needle in text


def test_driver_grid_is_bounded_and_keeps_the_last_partial_batch(
    document: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """#17350: the driver at 4 mm has 1,030,848 cells on the original grid."""
    primitives = volume._primitives(document)
    pelvis = primitives[PELVIS]
    sizes: list[int] = []

    def observe(points: volume.Array) -> NDArray[np.bool_]:
        sizes.append(len(points))
        return pelvis.contains(points)

    primitives[PELVIS] = replace(pelvis, contains=observe)
    monkeypatch.setattr(volume, "_primitives", lambda _: primitives)
    audit = audit_trunk_girdle_volume(document)
    assert max(sizes) <= 65_536
    assert sum(sizes) == 1_030_848
    assert 0 < sizes[-1] < max(sizes)

    # Frozen counts from the dense midpoint grid, including all disjoint pairs.
    cell = DEFAULT_GRID_SPACING_M**3
    assert audit.union_volume_m3 == 370_104 * cell
    assert audit.quadrature_relative_error == abs(
        19_377 * cell / audit.volume_m3[CLAVICLES[0]] - 1.0
    )
    pairs = combinations((PELVIS, MIDDLE, UPPER, *CLAVICLES), 2)
    assert [audit.overlap_between(*pair) for pair in pairs] == [
        n * cell for n in (10_260, 0, 0, 0, 15_237, 0, 0, 4_011, 4_018, 4_177)
    ]
