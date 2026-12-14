"""Planar MuJoCo WSCG hand loads: contract, identity and mechanism tests.

Frames, signs and the counterfactual definitions live in ``wscg_planar_mujoco``.
Each threshold here is a measured property of this model on this program, not a
fitted allowance: the multiplier decomposition reproduces ``qfrc_constraint`` to
0.0 and the out-of-plane force is 0.0 by construction, while the additive force
split fails by about half the base magnitude -- which is why ``zvcf`` is
evaluated by the engine, not defined as base - ztcf.
"""

from __future__ import annotations

import ast
import csv
import itertools
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.research.proximal_distal_energy import wscg_planar_mujoco as port
from scripts.research.proximal_distal_energy.run_two_hand_wscg_analysis import RAW_DIR
from scripts.research.proximal_distal_energy.run_two_hand_wscg_case import (
    _require_case_analysis_inputs,
)

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]

#: Dependency closure a license-free port may import, and nothing else.
_ALLOWED_IMPORTS = {
    "__future__",
    "dataclasses",
    "typing",
    "numpy",
    "mujoco",
    "scripts.research.proximal_distal_energy.two_hand_wrench",
    "src.shared.python.contracts",
    "src.shared.python.core.constants",
}


@pytest.fixture(scope="module")
def cases() -> dict[str, dict[str, np.ndarray]]:
    return port.run_cases()


def _vector(
    case: dict[str, np.ndarray], stem: str, index: int, unit: str
) -> np.ndarray:
    return np.array([case[f"{stem}_{axis}_{unit}"][index] for axis in "xyz"])


def _archived(name: str, column: str, limit: int = 250) -> np.ndarray:
    with (RAW_DIR / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        rows = itertools.islice(csv.DictReader(handle), limit)
        return np.array([float(row[column]) for row in rows])


def test_port_imports_no_matlab_bindings() -> None:
    tree = ast.parse(Path(port.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert imported <= _ALLOWED_IMPORTS
    assert not [m for m in imported if "matlab" in m.lower() or "Simscape" in m]


def test_grip_sites_coincide_at_the_address_pose() -> None:
    model = port.build_model()
    data = port.mujoco.MjData(model)
    port.mujoco.mj_forward(model, data)
    assert float(np.linalg.norm(port.closure_gap_m(model, data))) <= 1e-12
    lead, trail = port.grip_points_m(model, data)
    assert float(np.linalg.norm(lead - trail)) == pytest.approx(
        port.GRIP_SEPARATION_M, rel=1e-9
    )


@pytest.mark.parametrize("case", ["base", "ztcf", "zvcf"])
def test_hand_loads_reproduce_mujoco_constraint_force(cases, case: str) -> None:
    residual = np.asarray(cases[case]["closure_residual_n"], dtype=float)
    assert residual.size > 1
    assert float(np.max(residual)) <= port.CLOSURE_ABS_TOLERANCE_N
    assert float(np.max(cases[case]["out_of_plane_force_n"])) <= 1e-12


def test_zero_joint_torque_still_loads_both_hands(cases) -> None:
    ztcf = cases["ztcf"]
    for column in ("lead_command_torque_nm", "trail_command_torque_nm"):
        assert float(np.max(np.abs(ztcf[column]))) == 0.0
    lead = np.max(np.linalg.norm([ztcf[key] for key in port._FORCE_KEYS[:3]], axis=0))
    assert float(lead) > 1.0, "the drift must still produce interaction force"


def test_separated_hand_forces_cancel_into_a_club_couple(cases) -> None:
    base = cases["base"]
    index = int(np.argmax(np.abs(base["force_moment_midpoint_y_nm"])))
    assert float(abs(base["force_moment_midpoint_y_nm"][index])) > 0.5
    lead = np.linalg.norm(_vector(base, "lead_force_global", index, "n"))
    trail = np.linalg.norm(_vector(base, "trail_force_global", index, "n"))
    net = np.linalg.norm(_vector(base, "resultant_force_global_source", index, "n"))
    assert float(net) < 0.5 * (lead + trail), "the two hands must largely cancel"


def test_counterfactual_bookkeeping_follows_the_archived_convention(cases) -> None:
    column = "trail_force_global_z_n"
    difference = cases["base"][column] - cases["ztcf"][column]
    np.testing.assert_allclose(
        cases["delta"][column], difference, rtol=0.0, atol=port.DELTA_ABS_TOLERANCE_N
    )
    # zvcf is an engine evaluation, not base - ztcf wearing another name.
    assert float(np.max(np.abs(cases["zvcf"][column] - difference))) > 1.0
    archived = _archived("delta", column) - (
        _archived("base", column) - _archived("ztcf", column)
    )
    scale = float(np.max(np.abs(_archived("base", column))))
    assert float(np.max(np.abs(archived))) <= 1e-9 * max(scale, 1.0)


def test_wrench_agrees_with_a_direct_three_dimensional_balance(cases) -> None:
    base = cases["base"]
    index = int(np.argmax(np.abs(base["force_moment_midpoint_y_nm"])))
    lead = _vector(base, "lead_force_global", index, "n")
    trail = _vector(base, "trail_force_global", index, "n")
    point_l = _vector(base, "lead_position", index, "m")
    point_t = _vector(base, "trail_position", index, "m")
    mid = 0.5 * (point_l + point_t)
    moment = np.cross(point_l - mid, lead) + np.cross(point_t - mid, trail)
    net = _vector(base, "resultant_force_global_source", index, "n")
    assert float(np.linalg.norm(lead + trail - net)) <= 1e-9
    emitted = float(base["equivalent_midpoint_couple_y_nm"][index])
    assert abs(float(moment @ port.PLANE_NORMAL) - emitted) <= 1e-9


def test_table_satisfies_the_repositories_case_input_contract(cases) -> None:
    for name in ("base", "ztcf", "delta"):
        _require_case_analysis_inputs(name, cases[name])
    # clubhead_speed_mph is a magnitude, so only base must be >= 0: the archived
    # delta is a signed difference of two speeds and may go negative.
    assert float(np.min(cases["base"]["clubhead_speed_mph"])) >= 0.0
    with pytest.raises(ValueError, match="unknown case"):
        _require_case_analysis_inputs("zvcf", cases["zvcf"])


def test_hand_loads_refuse_a_non_equality_constraint_row() -> None:
    model = port.build_model()
    data = port.mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qpos[port.LIMITED_COORDINATE] = port.BEYOND_LIMIT_COORDINATE
    data.qvel[:] = 0
    with pytest.raises(ValueError, match="equality"):
        port.hand_loads(model, data)


def test_disable_flag_lookup_covers_both_mujoco_enum_generations() -> None:
    """#16725 review finding 1: the module must import on either bit layout.

    MuJoCo <= 3.3 exposes the single PASSIVE umbrella bit and lacks
    SPRING/DAMPER; 3.8.0 drops PASSIVE for the per-term bits. A default
    argument is evaluated eagerly, so the 3.8 expression must never be
    reached on a legacy enum (and vice versa) — the union has to be
    resolved lazily and match the installed enum.
    """

    class _LegacyBits:
        mjDSBL_GRAVITY = 1
        mjDSBL_PASSIVE = 4

    class _SplitBits:
        mjDSBL_GRAVITY = 1
        mjDSBL_SPRING = 8
        mjDSBL_DAMPER = 16
        mjDSBL_FRICTIONLOSS = 32

    assert port.resolve_zvcf_disable_flags(_LegacyBits) == 5
    assert port.resolve_zvcf_disable_flags(_SplitBits) == 57
    installed = port.mujoco.mjtDisableBit
    flags = port._ZVCF_DISABLE_FLAGS
    assert flags & int(installed.mjDSBL_GRAVITY)
    if hasattr(installed, "mjDSBL_PASSIVE"):
        assert flags & int(installed.mjDSBL_PASSIVE)
    else:
        for name in ("mjDSBL_SPRING", "mjDSBL_DAMPER", "mjDSBL_FRICTIONLOSS"):
            assert flags & int(getattr(installed, name))
