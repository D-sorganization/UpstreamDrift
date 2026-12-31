"""What the inertia view draws is what the compiled MuJoCo model integrates (#18146)."""

from __future__ import annotations

import xml.etree.ElementTree as ET  # nosec B405 - construction only
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from scripts.check_inertia_view_parity import CASES, drawn_matrices, spec_bytes
from src.engines.physics_engines.mujoco.python import full_body_mjcf
from src.engines.physics_engines.mujoco.python.inertia_view_parity import (
    ViewParity,
    check_inertia_view,
    markdown_table,
)

pytestmark = pytest.mark.unit


def parity(case: str, **options: Any) -> ViewParity:
    return check_inertia_view(spec_bytes(case), drawn_matrices, samples=3, **options)


def failed(result: ViewParity) -> list[str]:
    return [row.segment for row in result.segments if not row.passed]


@pytest.mark.parametrize("case", [name for name in CASES if name != "club-975d"])
def test_every_drawn_segment_matches_the_compiled_model(case: str) -> None:
    result = parity(case)
    assert result.passed, markdown_table(result)
    assert result.drawn_mass_kg == pytest.approx(result.engine_mass_kg, abs=1e-9)
    assert result.armature_kg_m2 == {}


def test_sourced_975d_shaft_passes_inertia_view_parity() -> None:
    """Verify Titleist 975D split-station shaft passes MuJoCo view and mass-matrix parity."""
    view = parity("club-975d")
    assert view.passed, markdown_table(view)
    assert view.matrix.passed, f"mass matrix max_error={view.matrix.max_error}"
    club_segments = [
        seg
        for seg in view.segments
        if any(b.endswith("Clubface Vector/Shaft Link 0") for b in seg.engine_bodies)
    ]
    assert len(club_segments) == 1
    club = club_segments[0]
    assert club.passed, markdown_table(view)
    assert any(b.endswith("Clubface Vector/Shaft Link 1") for b in club.engine_bodies)
    assert club.com_error_m < 1e-4
    assert club.inertia_error_kg_m2 < 1e-4


def test_club_975d_export_compiles_with_stations_on_shaft_line() -> None:
    """Compile exported 975D MJCF and check station spacing and shaft-line collinearity."""
    xml, meta = full_body_mjcf.export_full_body_mjcf(spec_bytes("club-975d"))
    assert xml and meta is not None
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    names = [model.body(i).name for i in range(model.nbody)]
    ids_0 = [
        i for i, n in enumerate(names) if n.endswith("Clubface Vector/Shaft Link 0")
    ]
    ids_1 = [
        i for i, n in enumerate(names) if n.endswith("Clubface Vector/Shaft Link 1")
    ]
    assert len(ids_0) == 1 and len(ids_1) == 1
    id0, id1 = ids_0[0], ids_1[0]

    pos0, pos1 = data.xpos[id0], data.xpos[id1]
    com0, com1 = data.xipos[id0], data.xipos[id1]
    assert float(np.linalg.norm(pos1 - pos0)) == pytest.approx(0.8399, abs=1e-4)
    assert model.body_mass[id0] + model.body_mass[id1] == pytest.approx(
        0.10746751968503937, rel=1e-9
    )
    assert model.body_inertia[id0].min() < 0.01 * model.body_inertia[id0].max()
    assert np.allclose(com0, com1, atol=1e-7)
    assert np.allclose(0.5 * (pos0 + pos1), com0, atol=1e-6)

    axis_col = int(np.argmin(model.body_inertia[id0]))
    shaft_axis = data.ximat[id0].reshape(3, 3)[:, axis_col]
    assert float(np.linalg.norm(np.cross(pos0 - com0, shaft_axis))) < 1e-6


@pytest.mark.parametrize(
    "placement",
    [np.eye(3).tolist(), np.full((4, 4), np.nan).tolist()],
    ids=["not-4x4", "not-finite"],
)
def test_975d_stations_reject_an_unusable_shaft_placement(placement: list) -> None:
    """Public export rejects these earlier, so check the helper's own contract."""
    element = ET.Element("body")
    with pytest.raises(ValueError, match="975D shaft placement"):
        full_body_mjcf._append_975d_stations(
            element, "club", {}, {"placement": placement}, np.eye(4), ()
        )
    assert len(element) == 0


@pytest.mark.parametrize("field", ["body_mass", "body_ipos", "body_inertia"])
def test_a_perturbed_engine_body_fails_its_segment(field: str) -> None:
    def perturb(model: Any) -> None:
        getattr(model, field)[model.body("tibia_r").id] *= 1.01

    assert failed(parity("anthro-driver", perturb=perturb)) == ["tibia_r"]


def test_turned_principal_axes_fail_their_segment() -> None:
    def perturb(model: Any) -> None:
        body = model.body("tibia_r").id
        quat = model.body_iquat[body] + [0.0, 0.05, 0.0, 0.0]
        model.body_iquat[body] = quat / np.linalg.norm(quat)

    assert failed(parity("anthro-driver", perturb=perturb)) == ["tibia_r"]


def test_armature_is_reported_apart_from_body_inertia() -> None:
    def perturb(model: Any) -> None:
        model.dof_armature[model.joint("knee_angle_r").dofadr[0]] = 0.25

    result = parity("anthro-driver", perturb=perturb)
    assert result.passed
    assert result.armature_kg_m2 == {"knee_angle_r": 0.25}
    assert "knee_angle_r" in markdown_table(result)


def test_a_solid_that_is_not_drawn_fails_its_segment() -> None:
    def drop_first(view: Any, sample: int) -> list[np.ndarray | None]:
        return [None, *drawn_matrices(view, sample)[1:]]

    result = check_inertia_view(spec_bytes("anthro-driver"), drop_first, samples=1)
    assert len(failed(result)) == 1
    assert "not drawn" in markdown_table(result)


def test_at_least_one_sample_is_required() -> None:
    with pytest.raises(ValueError, match="samples"):
        check_inertia_view(spec_bytes("anthro-driver"), drawn_matrices, samples=0)


def test_mass_matrix_includes_armature_once_at_every_pose() -> None:
    """Check the kinetic-energy projection on mixed joint types."""

    def add_armature(model: Any) -> None:
        model.dof_armature[:] = np.linspace(0.01, 0.2, model.nv)

    result = parity("anthro-iron7", perturb=add_armature, seed=18146)
    assert result.matrix.passed
    assert result.matrix.max_error < 1e-9
    assert result.matrix.samples == 3
    assert "Generalized Mass Matrix" in markdown_table(result)


@pytest.mark.parametrize("error", [0.125, np.nan])
def test_matrix_gate_catches_an_isolated_early_discrepancy(
    monkeypatch: pytest.MonkeyPatch, error: float
) -> None:
    """An off-diagonal mismatch must fail even if all body checks pass."""
    from src.engines.physics_engines.mujoco.python import inertia_view_parity as gate

    original = gate.full_mass_matrix
    calls = []

    def changed(mj: Any, model: Any, data: Any) -> np.ndarray:
        matrix = original(mj, model, data)
        calls.append(data.qpos.copy())
        if len(calls) == 1:
            matrix[1, 3] += error
        return matrix

    monkeypatch.setattr(gate, "full_mass_matrix", changed)
    result = parity("anthro-driver")
    assert len(calls) == 3
    assert not np.array_equal(calls[0], calls[-1])
    assert not failed(result)
    assert not result.passed
    assert not result.matrix.passed
    assert result.matrix.sample == 0
    assert result.matrix.entry == (1, 3)
    assert result.matrix.units == "kg·m"
    assert result.matrix.max_error == pytest.approx(
        error if np.isfinite(error) else np.inf
    )
    assert "Generalized Mass Matrix: **FAIL**" in markdown_table(result)


def test_matrix_reconstruction_uses_drawn_inertia() -> None:
    """A change confined to the exported geometry changes joint-space inertia."""

    def enlarge(view: Any, sample: int) -> list[np.ndarray | None]:
        matrices = drawn_matrices(view, sample)
        for record, matrix in zip(view.document["solids"], matrices, strict=True):
            if record["body"] == "tibia_r" and matrix is not None:
                matrix[:3, :3] *= 1.1
        return matrices

    result = check_inertia_view(spec_bytes("anthro-driver"), enlarge, samples=2)
    assert failed(result) == ["tibia_r"]
    assert not result.matrix.passed
    assert result.matrix.max_error > 1e-5
