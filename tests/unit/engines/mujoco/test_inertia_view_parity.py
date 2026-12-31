"""What the inertia view draws is what the compiled MuJoCo model integrates (#18146)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.check_inertia_view_parity import CASES, drawn_matrices, spec_bytes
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


def test_sourced_975d_shaft_is_reported_as_a_mismatch() -> None:
    """The engine lumps the X100 shaft into stations; the view draws the solid."""
    result = parity("club-975d")
    (name,) = failed(result)
    row = next(row for row in result.segments if row.segment == name)
    assert any(body.endswith("Shaft Link 0") for body in row.engine_bodies)
    assert row.mass_error_kg <= 1e-9
    assert row.com_error_m > 1e-3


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
