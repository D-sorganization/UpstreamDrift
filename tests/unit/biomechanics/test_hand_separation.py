"""Failing-first unit and compiled closure tests for trail-hand spec separation."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.biomechanics.hand_separation import separate_trail_hand

pytestmark = pytest.mark.unit

_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
)


def _find_spec_body(spec: Mapping[str, Any], ref: str) -> dict[str, Any]:
    bare = ref.removeprefix("solid_reference:")
    matches = [b for b in spec["bodies"] if b["name"] in (ref, bare)]
    assert len(matches) == 1
    return matches[0]


def _total_mass(spec: Mapping[str, Any]) -> float:
    return sum(float(s["mass_kg"]) for b in spec["bodies"] for s in b["solids"])


def _mj_body_mass(model: Any, short_name: str) -> float:
    matches = [
        float(model.body_mass[i])
        for i in range(model.nbody)
        if model.body(i).name == short_name
        or model.body(i).name.endswith(f"/{short_name}")
    ]
    assert len(matches) == 1
    return matches[0]


def test_separate_trail_hand_pure_transform_and_postconditions() -> None:
    spec = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    snapshot = copy.deepcopy(spec)

    separated = separate_trail_hand(spec)

    assert spec == snapshot
    assert set(separated.keys()) == set(spec.keys())
    for key in spec:
        if key != "bodies":
            assert separated[key] == spec[key]

    ref_a = spec["closure"]["body_a"]
    ref_b = spec["closure"]["body_b"]
    old_a = _find_spec_body(spec, ref_a)
    old_b = _find_spec_body(spec, ref_b)
    new_a = _find_spec_body(separated, ref_a)
    new_b = _find_spec_body(separated, ref_b)

    for b_old, b_new in zip(spec["bodies"], separated["bodies"], strict=True):
        if b_old["name"] not in (old_a["name"], old_b["name"]):
            assert b_new == b_old

    assert [s["name"].rsplit("/", 1)[-1] for s in old_b["solids"]] == [
        "Clubhead",
        "Rigid Shaft",
        "Grip",
        "LHand",
        "LHandStandoff",
        "RHand",
    ]
    assert [s["name"].rsplit("/", 1)[-1] for s in new_b["solids"]] == [
        "Clubhead",
        "Rigid Shaft",
        "Grip",
        "LHand",
        "LHandStandoff",
    ]
    assert len(old_a["solids"]) == 1
    assert old_a["solids"][0]["mass_kg"] == pytest.approx(0.01, abs=1e-15)
    assert len(new_a["solids"]) == 2

    moved = new_a["solids"][-1]
    orig_rhand = next(s for s in old_b["solids"] if s["name"].endswith("/RHand"))
    assert moved["name"] == "GolfSwing3D_Kinetic/Grip/RHand"
    assert moved["mass_kg"] == pytest.approx(0.5491357853472616, abs=1e-15)
    assert moved["com_m"] == orig_rhand["com_m"]
    assert moved["inertia_com_kg_m2"] == orig_rhand["inertia_com_kg_m2"]

    pa = np.asarray(spec["closure"]["placement_a"], dtype=np.float64)
    pb = np.asarray(spec["closure"]["placement_b"], dtype=np.float64)
    old_p = np.asarray(orig_rhand["placement"], dtype=np.float64)
    np.testing.assert_allclose(
        moved["placement"], pa @ np.linalg.inv(pb) @ old_p, atol=1e-14
    )
    assert _total_mass(separated) == pytest.approx(_total_mass(spec), abs=1e-14)


def test_separate_trail_hand_precondition_failures() -> None:
    spec = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    once = separate_trail_hand(spec)
    with pytest.raises(ValueError, match="/RHand"):
        separate_trail_hand(once)

    no_closure = copy.deepcopy(spec)
    no_closure.pop("closure")
    with pytest.raises(ValueError, match="closure"):
        separate_trail_hand(no_closure)

    missing_body = copy.deepcopy(spec)
    missing_body["closure"]["body_a"] = "solid_reference:Missing/Body"
    with pytest.raises(ValueError, match="body_a"):
        separate_trail_hand(missing_body)

    bad_matrix = copy.deepcopy(spec)
    bad_matrix["closure"]["placement_a"][0][0] = True
    with pytest.raises(ValueError, match="bool"):
        separate_trail_hand(bad_matrix)


@pytest.mark.parametrize("key", ["placement_a", "placement_b"])
@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf"), "1.0", None]
)
def test_separate_trail_hand_rejects_invalid_matrix_entries(
    key: str, bad: object
) -> None:
    spec = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    spec["closure"][key][0][3] = bad
    with pytest.raises(ValueError, match=f"closure.{key}"):
        separate_trail_hand(spec)


@pytest.mark.parametrize("bad", [None, [], "spec"])
def test_separate_trail_hand_rejects_non_mapping_spec(bad: Any) -> None:
    with pytest.raises(ValueError, match="Mapping"):
        separate_trail_hand(bad)


def test_compiled_masses_and_closed_loop_subtree_com_parity() -> None:
    mujoco = pytest.importorskip("mujoco")
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    raw_bytes = _FIXTURE.read_bytes()
    sep_spec = separate_trail_hand(json.loads(raw_bytes.decode("utf-8")))
    sep_bytes = json.dumps(sep_spec).encode("utf-8")

    xml_unsep, _ = export_full_body_mjcf(raw_bytes, club_hand_partition=True)
    xml_sep, _ = export_full_body_mjcf(sep_bytes, club_hand_partition=True)
    m_unsep = mujoco.MjModel.from_xml_string(xml_unsep)
    m_sep = mujoco.MjModel.from_xml_string(xml_sep)

    assert _mj_body_mass(m_sep, "LHandBody") == pytest.approx(
        0.5591357853472616, abs=1e-12
    )
    assert _mj_body_mass(m_sep, "Clubface Vector") == pytest.approx(0.313, abs=1e-12)
    assert _mj_body_mass(m_sep, "RHandStandoff") == pytest.approx(
        0.5591357853472616, abs=1e-12
    )
    assert [m_sep.joint(i).name for i in range(m_sep.njnt)] == [
        m_unsep.joint(i).name for i in range(m_unsep.njnt)
    ]
    assert m_sep.neq == 1

    d_unsep = mujoco.MjData(m_unsep)
    d_sep = mujoco.MjData(m_sep)
    mujoco.mj_forward(m_unsep, d_unsep)
    mujoco.mj_forward(m_sep, d_sep)
    assert np.linalg.norm(d_sep.subtree_com[0] - d_unsep.subtree_com[0]) > 1e-4

    s1, s2 = int(m_sep.eq_obj1id[0]), int(m_sep.eq_obj2id[0])

    def _weld_residual(q: np.ndarray) -> np.ndarray:
        d_sep.qpos[:] = q
        mujoco.mj_kinematics(m_sep, d_sep)
        dp = d_sep.site_xpos[s1] - d_sep.site_xpos[s2]
        r1 = d_sep.site_xmat[s1].reshape(3, 3)
        r2 = d_sep.site_xmat[s2].reshape(3, 3)
        return np.concatenate([dp, Rotation.from_matrix(r1 @ r2.T).as_rotvec()])

    sol = least_squares(
        _weld_residual, m_sep.qpos0.copy(), xtol=1e-15, ftol=1e-15, gtol=1e-15
    )
    assert np.linalg.norm(sol.fun) < 1e-12

    d_sep.qpos[:] = sol.x
    d_unsep.qpos[:] = sol.x
    mujoco.mj_forward(m_sep, d_sep)
    mujoco.mj_forward(m_unsep, d_unsep)
    assert np.linalg.norm(d_sep.subtree_com[0] - d_unsep.subtree_com[0]) < 1e-10
