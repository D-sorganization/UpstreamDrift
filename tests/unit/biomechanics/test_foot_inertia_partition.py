"""Whole-foot closure in the neutral stance, independent of display geometry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.biomechanics import foot_inertia_partition as foot
from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row

pytestmark = pytest.mark.unit
MODELS = Path(__file__).resolve().parents[3] / "docs/development/full_body_models"


def _spec(model: str = "iron7") -> dict[str, Any]:
    return json.loads((MODELS / f"full_body_spec_anthro_{model}.json").read_bytes())


@pytest.mark.parametrize("side", ["l", "r"])
@pytest.mark.parametrize("model", ["iron7", "driver_v2"])
def test_neutral_foot_recovers_table_in_calcaneus_frame(model: str, side: str) -> None:
    spec = _spec(model)
    before = json.dumps(spec)
    parts = foot.foot_inertias(spec, side)
    assert json.dumps(spec) == before
    assert set(parts) == {f"{name}_{side}" for name in ("talus", "calcn", "toes")}

    # The public fixtures have aligned neutral axes and zero follower offsets.
    joints = {j["child"]: j for j in spec["joints"]}
    shifts = {
        f"talus_{side}": -np.array(joints[f"calcn_{side}"]["parent_to_base"])[:3, 3],
        f"calcn_{side}": np.zeros(3),
        f"toes_{side}": np.array(joints[f"toes_{side}"]["parent_to_base"])[:3, 3],
    }
    length = spec["anthropometry"]["segments"]["foot"]["length_m"]
    row = table4_row("foot_heel_ttip", "male")
    mass = spec["subject"]["mass_kg"] * row.mass_fraction
    target = length * np.array([row.com_fraction, 0.1, 0])
    assert sum(p.mass_kg for p in parts.values()) == pytest.approx(mass, abs=1e-12)
    first = np.zeros(3)
    tensor = np.zeros((3, 3))
    for name, part in parts.items():
        com = shifts[name] + part.com_m
        first += part.mass_kg * com
        d = com - target
        tensor += part.inertia_com_kg_m2 + part.mass_kg * (
            np.dot(d, d) * np.eye(3) - np.outer(d, d)
        )
        moments = np.linalg.eigvalsh(part.inertia_com_kg_m2)
        assert moments[0] > 0 and moments[2] < moments[0] + moments[1]
        radii = np.sqrt(moments / part.mass_kg) / length
        assert radii.min() > 0.02
        assert radii.max() < (0.10 if name.startswith("talus") else 0.35)
    np.testing.assert_allclose(first / mass, target, rtol=0, atol=1e-12)
    expected = mass * np.diag((length * np.array(row.radii)[[2, 0, 1]]) ** 2)
    np.testing.assert_allclose(tensor, expected, rtol=0, atol=1e-12)


def test_cannot_hide_impossible_offsets_or_mixed_target_rows() -> None:
    spec = _spec()
    joint = next(j for j in spec["joints"] if j["child"] == "toes_r")
    joint["parent_to_base"][0][3] = 0.7
    with pytest.raises(ValueError, match="calcn_r"):
        foot.foot_inertias(spec, "r")
    spec = _spec()
    spec["anthropometry"]["segments"]["foot"]["radii"][0] += 0.001
    with pytest.raises(ValueError, match="row"):
        foot.foot_inertias(spec, "r")


def test_other_reference_row_and_scaled_length_ignore_display_and_old_tensor() -> None:
    spec = _spec()
    row = table4_row("foot_heel_ttip", "female")
    spec["anthropometry"]["segments"]["foot"] = {
        "mass_fraction": row.mass_fraction,
        "length_m": row.length_m * 1.05,
        "radii": row.radii,
        "com_fraction": row.com_fraction,
    }
    spec.pop("visual_hints", None)
    talus = next(b for b in spec["bodies"] if b["name"] == "talus_l")
    talus["solids"][0]["inertia_com_kg_m2"] = np.eye(3).tolist()
    parts = foot.foot_inertias(spec, "l")
    assert sum(p.mass_kg for p in parts.values()) == pytest.approx(
        78 * row.mass_fraction
    )
    inertia = parts["talus_l"]
    expected = 0.4 * inertia.mass_kg * (0.09 * row.length_m * 1.05) ** 2
    np.testing.assert_allclose(inertia.inertia_com_kg_m2, expected * np.eye(3))


@pytest.mark.parametrize("bad", [True, 0, -1, [78], float("nan"), "78"])
def test_rejects_bad_subject_mass(bad: object) -> None:
    spec = _spec()
    spec["subject"]["mass_kg"] = bad
    with pytest.raises(ValueError, match="mass_kg"):
        foot.foot_inertias(spec, "l")


def test_rejects_displaced_solids_and_incompatible_frames() -> None:
    spec = _spec()
    talus = next(b for b in spec["bodies"] if b["name"] == "talus_l")
    talus["solids"][0]["placement"][0][3] = 0.01
    with pytest.raises(ValueError, match="placement"):
        foot.foot_inertias(spec, "l")
    joint = next(j for j in spec["joints"] if j["child"] == "calcn_r")
    joint["child_to_follower"] = np.eye(4).tolist()
    with pytest.raises(ValueError, match="aligned"):
        foot.foot_inertias(spec, "r")
    joint["child_to_follower"][0][0] = -1
    with pytest.raises(ValueError, match="rigid"):
        foot.foot_inertias(spec, "r")
