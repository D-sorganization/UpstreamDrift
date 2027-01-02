"""The iron head tensor follows the head shape, on request (#18135)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.biomechanics.clubhead_inertia import with_mesh_head_inertia
from src.shared.python.model_appearance.club_head_mesh import (
    club_face_normal,
    face_roll_rotation,
    head_to_club_rotation,
    load_club_head,
)

pytestmark = pytest.mark.unit

MODELS = Path(__file__).resolve().parents[3] / "docs/development/full_body_models"
ROLL_DEG = -48.99


def _spec(club: str = "iron7") -> dict[str, Any]:
    return json.loads((MODELS / f"full_body_spec_anthro_{club}.json").read_bytes())


def _head(spec: dict[str, Any]) -> dict[str, Any]:
    (solid,) = [
        s
        for b in spec["bodies"]
        for s in b["solids"]
        if s["name"].endswith("/Clubhead")
    ]
    return solid


def _tensor(spec: dict[str, Any]) -> np.ndarray:
    return np.asarray(_head(spec)["inertia_com_kg_m2"], dtype=float)


def test_only_the_head_tensor_changes_in_a_plain_json_copy() -> None:
    spec = _spec()
    snapshot = copy.deepcopy(spec)
    result = with_mesh_head_inertia(spec)
    assert spec == snapshot
    json.dumps(result)
    assert not np.allclose(_tensor(result), _tensor(spec), rtol=0.01)
    _head(result)["inertia_com_kg_m2"] = _head(spec)["inertia_com_kg_m2"]
    assert result == spec


def test_long_axis_is_heel_toe_and_largest_moment_is_about_the_face() -> None:
    tensor = _tensor(with_mesh_head_inertia(_spec()))
    head = load_club_head("iron7")
    toe = face_roll_rotation(ROLL_DEG) @ head_to_club_rotation(head) @ [0.0, 0.0, 1.0]
    moments, axes = np.linalg.eigh(tensor)
    assert abs(axes[:, 0] @ toe) > 0.999
    assert abs(axes[:, 2] @ club_face_normal(head, ROLL_DEG)) > 0.999
    np.testing.assert_allclose(
        moments, [4.2096e-05, 1.24076e-04, 1.55455e-04], rtol=1e-3
    )
    assert moments[0] + moments[1] > moments[2]


def test_idempotent_and_linear_in_mass() -> None:
    once = with_mesh_head_inertia(_spec())
    np.testing.assert_allclose(_tensor(with_mesh_head_inertia(once)), _tensor(once))
    heavy = _spec()
    _head(heavy)["mass_kg"] *= 2.0
    np.testing.assert_allclose(
        _tensor(with_mesh_head_inertia(heavy)), 2.0 * _tensor(once), rtol=1e-12
    )


def test_left_handed_tensor_is_the_mirror_image() -> None:
    left = _spec()
    left["subject"]["handedness"] = "left"
    mirror = np.diag([-1.0, 1.0, 1.0])
    expected = mirror @ _tensor(with_mesh_head_inertia(_spec())) @ mirror
    np.testing.assert_allclose(
        _tensor(with_mesh_head_inertia(left)), expected, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("mass", [0.0, -0.1, float("nan"), None, True])
def test_bad_mass_is_rejected(mass: object) -> None:
    spec = _spec()
    _head(spec)["mass_kg"] = mass
    with pytest.raises(ValueError, match="mass_kg"):
        with_mesh_head_inertia(spec)


@pytest.mark.parametrize("mass", [1e308, 5e-324, 1e-320])
def test_mass_without_a_representable_tensor_is_rejected(mass: float) -> None:
    spec = _spec()
    _head(spec)["mass_kg"] = mass
    with pytest.raises(ValueError, match="mass_kg"):
        with_mesh_head_inertia(spec)


def test_rejects_rotated_head_axes_and_non_mappings() -> None:
    spec = _spec()
    _head(spec)["placement"][0][0] = -1.0
    with pytest.raises(ValueError, match="axes"):
        with_mesh_head_inertia(spec)
    with pytest.raises(ValueError, match="mapping"):
        with_mesh_head_inertia([])  # type: ignore[arg-type]


def test_wood_and_missing_head_are_rejected() -> None:
    with pytest.raises(ValueError, match="iron"):
        with_mesh_head_inertia(_spec("driver"))
    spec = _spec()
    for body in spec["bodies"]:
        body["solids"] = [
            s for s in body["solids"] if not s["name"].endswith("/Clubhead")
        ]
    with pytest.raises(ValueError, match="Clubhead"):
        with_mesh_head_inertia(spec)


def test_compiled_model_keeps_its_mass_and_takes_the_new_tensor() -> None:
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    before, after = [
        mujoco.MjModel.from_xml_string(
            export_full_body_mjcf(json.dumps(spec).encode("utf-8"))[0]
        )
        for spec in (_spec(), with_mesh_head_inertia(_spec()))
    ]
    assert after.body_mass.sum() == pytest.approx(before.body_mass.sum(), abs=1e-12)
    changed = np.abs(after.body_inertia - before.body_inertia).max(axis=1) > 1e-9
    names = [after.body(i).name for i in np.flatnonzero(changed)]
    assert len(names) == 1 and names[0].endswith("Clubface Vector")
