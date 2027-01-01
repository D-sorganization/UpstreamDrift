"""Opt-in adoption of the partitioned foot inertias into a spec copy (#18149)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.biomechanics.foot_inertia_partition import (
    foot_inertias,
    with_foot_inertias,
)

pytestmark = pytest.mark.unit

MODELS = Path(__file__).resolve().parents[3] / "docs/development/full_body_models"
MODEL_NAMES = ("iron7", "driver")
FOOT_BODIES = tuple(f"{p}_{s}" for s in "rl" for p in ("talus", "calcn", "toes"))
CHANGED_KEYS = ("mass_kg", "com_m", "inertia_com_kg_m2")
RTOL = 1e-12
PRINTED_RTOL = 1e-6  # reference masses are quoted to seven significant figures


def _assert_close(actual: Any, expected: Any) -> None:
    """Bound the error by the Frobenius norm of the expected value."""
    error = np.linalg.norm(np.subtract(actual, expected))
    assert error <= RTOL * np.linalg.norm(expected)


def _spec(model: str = "iron7") -> dict[str, Any]:
    return json.loads((MODELS / f"full_body_spec_anthro_{model}.json").read_bytes())


def _bodies(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {body["name"]: body for body in spec["bodies"]}


def _total_mass(spec: dict[str, Any]) -> float:
    return sum(s["mass_kg"] for body in spec["bodies"] for s in body["solids"])


def test_only_foot_mass_properties_change_in_a_plain_json_copy() -> None:
    spec = _spec()
    snapshot = copy.deepcopy(spec)
    adopted = with_foot_inertias(spec)
    assert spec == snapshot
    json.dumps(adopted)

    expected = {**foot_inertias(spec, "r"), **foot_inertias(spec, "l")}
    restored = copy.deepcopy(adopted)
    for name in FOOT_BODIES:
        solid = _bodies(adopted)[name]["solids"][0]
        assert type(solid["mass_kg"]) is float
        assert all(type(v) is float for v in solid["com_m"])
        assert all(type(v) is float for row in solid["inertia_com_kg_m2"] for v in row)
        part = expected[name]
        assert solid["mass_kg"] == part.mass_kg
        np.testing.assert_array_equal(solid["com_m"], part.com_m)
        np.testing.assert_array_equal(
            solid["inertia_com_kg_m2"], part.inertia_com_kg_m2
        )
        original = _bodies(spec)[name]["solids"][0]
        target = _bodies(restored)[name]["solids"][0]
        target.update({key: original[key] for key in CHANGED_KEYS})
    assert restored == spec


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_foot_and_total_mass_deltas(model: str) -> None:
    spec = _spec(model)
    adopted = with_foot_inertias(spec)
    for side in "rl":
        for document, mass in ((spec, 1.650645), (adopted, 1.068600)):
            feet = sum(
                _bodies(document)[f"{part}_{side}"]["solids"][0]["mass_kg"]
                for part in ("talus", "calcn", "toes")
            )
            assert feet == pytest.approx(mass, rel=PRINTED_RTOL)
    drop = _total_mass(spec) - _total_mass(adopted)
    assert drop == pytest.approx(1.1640908, rel=PRINTED_RTOL)


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_applying_twice_changes_nothing_more(model: str) -> None:
    once = with_foot_inertias(_spec(model))
    twice = with_foot_inertias(once)
    for name in FOOT_BODIES:
        first, second = (_bodies(d)[name]["solids"][0] for d in (once, twice))
        for key in CHANGED_KEYS:
            _assert_close(second[key], first[key])


def _drop_anthropometry(spec: dict[str, Any]) -> None:
    del spec["anthropometry"]


def _displace_talus(spec: dict[str, Any]) -> None:
    _bodies(spec)["talus_r"]["solids"][0]["placement"][0][3] = 0.01


def _drop_tensor(spec: dict[str, Any]) -> None:
    del _bodies(spec)["toes_l"]["solids"][0]["inertia_com_kg_m2"]


@pytest.mark.parametrize("damage", [_drop_anthropometry, _displace_talus, _drop_tensor])
def test_rejects_malformed_specs_without_mutation(damage: Any) -> None:
    spec = _spec()
    damage(spec)
    snapshot = copy.deepcopy(spec)
    with pytest.raises(ValueError):
        with_foot_inertias(spec)
    assert spec == snapshot


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1.0, 0.0, "1"])
@pytest.mark.parametrize("field", ["subject", "foot", "solid"])
def test_rejects_invalid_numbers_without_mutation(field: str, value: Any) -> None:
    spec = _spec()
    target, key = {
        "subject": (spec["subject"], "mass_kg"),
        "foot": (spec["anthropometry"]["segments"]["foot"], "length_m"),
        "solid": (_bodies(spec)["calcn_l"]["solids"][0], "mass_kg"),
    }[field]
    target[key] = value
    snapshot = repr(spec)
    with pytest.raises(ValueError):
        with_foot_inertias(spec)
    assert repr(spec) == snapshot


def test_rejects_a_non_mapping() -> None:
    with pytest.raises(ValueError, match="Mapping"):
        with_foot_inertias([])  # type: ignore[arg-type]


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_compiled_mujoco_takes_the_foot_mass_properties(model: str) -> None:
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    spec = _spec(model)
    xml, _ = export_full_body_mjcf(json.dumps(with_foot_inertias(spec)).encode())
    compiled = mujoco.MjModel.from_xml_string(xml)
    expected = {**foot_inertias(spec, "r"), **foot_inertias(spec, "l")}
    for name, part in expected.items():
        body = compiled.body(name)
        _assert_close(body.mass[0], part.mass_kg)
        _assert_close(np.sort(body.inertia), np.linalg.eigvalsh(part.inertia_com_kg_m2))
