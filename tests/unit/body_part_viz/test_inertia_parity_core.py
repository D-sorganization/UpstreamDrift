"""The inertia parity comparison needs no particular physics engine (#18146).

The fake engine is analytic: one body turns about the world z axis and another,
made of two welded spec bodies, slides along the world x axis. All values are
synthetic.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.club_inertia_partition import (
    RigidInertia,
    combine_inertias,
)
from src.shared.python.body_part_viz.inertia_export import InertiaView
from src.shared.python.body_part_viz.inertia_parity import (
    EngineSegment,
    ViewParity,
    check_inertia_parity,
    markdown_table,
)

pytestmark = pytest.mark.unit

_SOLIDS = {
    "turner": (2.0, (0.30, 0.10, 0.00), np.diag([0.020, 0.030, 0.040])),
    "slider": (3.0, (0.00, 0.20, 0.10), np.diag([0.050, 0.060, 0.070])),
    "rider": (1.0, (0.10, 0.00, -0.20), np.diag([0.008, 0.009, 0.010])),
}
_SEGMENT_BODIES = {"turning": ("turner",), "sliding": ("slider", "rider")}


def _spec() -> bytes:
    bodies = [
        {
            "name": name,
            "solids": [
                {
                    "name": f"{name}/box",
                    "mass_kg": mass,
                    "com_m": list(com),
                    "inertia_com_kg_m2": tensor.tolist(),
                    "placement": np.eye(4).tolist(),
                }
            ],
        }
        for name, (mass, com, tensor) in _SOLIDS.items()
    ]
    return json.dumps(
        {"coordinate_order": ["turn", "slide"], "bodies": bodies}
    ).encode()


class FakeEngine:
    """Two degrees of freedom with a closed-form mass matrix."""

    name = "Fake"
    version = "1"
    dof_names = ("turn", "slide")
    linear_dofs = (False, True)

    def __init__(self) -> None:
        self.inertials = {
            segment: combine_inertias([RigidInertia(*_SOLIDS[b]) for b in bodies])
            for segment, bodies in _SEGMENT_BODIES.items()
        }
        self.armature = np.zeros(2)
        self.matrix_error = np.zeros((2, 2))
        self._q = np.zeros(2)

    def segments(self) -> Mapping[str, EngineSegment]:
        return {
            segment: EngineSegment(bodies, self.inertials[segment])
            for segment, bodies in _SEGMENT_BODIES.items()
        }

    def segment_of(self, body: str) -> str:
        return next(k for k, bodies in _SEGMENT_BODIES.items() if body in bodies)

    def set_pose(self, configuration: np.ndarray) -> None:
        self._q = np.array(configuration, dtype=float)

    def segment_frame(self, segment: str) -> np.ndarray:
        frame = np.eye(4)
        if segment == "turning":
            frame[:3, :3] = Rotation.from_euler("z", self._q[0]).as_matrix()
        else:
            frame[0, 3] = self._q[1]
        return frame

    def body_poses(self, configuration: np.ndarray) -> Mapping[str, np.ndarray]:
        self.set_pose(configuration)
        return {
            body: self.segment_frame(segment)
            for segment, bodies in _SEGMENT_BODIES.items()
            for body in bodies
        }

    def jacobians(
        self, segment: str, point_world_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        linear, angular = np.zeros((3, 2)), np.zeros((3, 2))
        if segment == "turning":
            angular[:, 0] = [0.0, 0.0, 1.0]
            linear[:, 0] = np.cross(angular[:, 0], point_world_m)
        else:
            linear[:, 1] = [1.0, 0.0, 0.0]
        return linear, angular

    def mass_matrix(self) -> np.ndarray:
        turning, sliding = self.inertials["turning"], self.inertials["sliding"]
        x, y, _ = turning.com_m
        about_z = turning.inertia_com_kg_m2[2, 2] + turning.mass_kg * (x * x + y * y)
        matrix = np.diag([about_z, sliding.mass_kg]) + np.diag(self.armature)
        return matrix + self.matrix_error


def _drawn(view: InertiaView, sample: int) -> list[np.ndarray | None]:
    matrices: list[np.ndarray | None] = []
    for j, axes in enumerate(view.semi_axes_m):
        matrix = np.eye(4)
        matrix[:3, :3] = view.rotations[sample, j] * axes
        matrix[:3, 3] = view.positions_m[sample, j]
        matrices.append(matrix)
    return matrices


def _check(engine: FakeEngine, **options: Any) -> ViewParity:
    return check_inertia_parity(_spec(), engine, _drawn, **options)


def _failed(result: ViewParity) -> list[str]:
    return [row.segment for row in result.segments if not row.passed]


def _alter(engine: FakeEngine, **changes: Any) -> None:
    old = engine.inertials["sliding"]
    values = {
        "mass_kg": old.mass_kg,
        "com_m": old.com_m,
        "inertia_com_kg_m2": old.inertia_com_kg_m2,
    }
    engine.inertials["sliding"] = RigidInertia(**{**values, **changes})


def test_an_unaltered_engine_passes() -> None:
    result = _check(FakeEngine())
    assert result.passed, markdown_table(result)
    assert result.drawn_mass_kg == pytest.approx(6.0)
    assert result.engine_mass_kg == pytest.approx(6.0)
    assert [row.engine_bodies for row in result.segments] == [
        ("turner",),
        ("slider", "rider"),
    ]
    assert result.matrix.samples == 3
    assert "Fake 1" in markdown_table(result)


@pytest.mark.parametrize(
    "changes",
    [
        {"mass_kg": 4.04},
        {"com_m": (0.0, 0.0, 0.0)},
        {"inertia_com_kg_m2": np.eye(3)},
    ],
    ids=["mass", "centre", "tensor"],
)
def test_one_altered_body_fails_its_segment(changes: dict[str, Any]) -> None:
    engine = FakeEngine()
    _alter(engine, **changes)
    assert _failed(_check(engine)) == ["sliding"]


@pytest.mark.parametrize("error", [0.125, np.nan, np.inf])
def test_a_wrong_mass_matrix_fails_with_passing_bodies(error: float) -> None:
    engine = FakeEngine()
    engine.matrix_error[0, 1] = error
    result = _check(engine)
    assert not _failed(result)
    assert not result.passed
    assert result.matrix.entry == (0, 1)
    assert result.matrix.units == "kg·m"


def test_armature_is_added_once_and_listed_by_coordinate() -> None:
    engine = FakeEngine()
    engine.armature = np.array([0.25, 0.0])
    result = _check(engine)
    assert result.passed, markdown_table(result)
    assert result.armature_kg_m2 == {"turn": 0.25}


def test_a_solid_that_is_not_drawn_fails_its_segment() -> None:
    def drop_first(view: InertiaView, sample: int) -> Sequence[np.ndarray | None]:
        return [None, *_drawn(view, sample)[1:]]

    result = check_inertia_parity(_spec(), FakeEngine(), drop_first, samples=1)
    assert _failed(result) == ["turning"]
    assert result.segments[0].undrawn_solids == ("turner/box",)


def test_a_mass_matrix_of_the_wrong_shape_is_refused() -> None:
    """A scalar or a short matrix would otherwise broadcast against the rebuild."""

    class Scalar(FakeEngine):
        def mass_matrix(self) -> np.ndarray:
            return np.zeros((1, 1))

    with pytest.raises(ValueError, match="mass matrix"):
        _check(Scalar())


def test_a_body_in_an_unlisted_segment_is_refused() -> None:
    class Lost(FakeEngine):
        def segment_of(self, body: str) -> str:
            return "elsewhere"

    with pytest.raises(ValueError, match="segment"):
        _check(Lost())


def test_at_least_one_sample_is_required() -> None:
    with pytest.raises(ValueError, match="samples"):
        _check(FakeEngine(), samples=0)


def test_the_comparison_imports_without_mujoco() -> None:
    code = (
        "import sys; sys.modules['mujoco'] = None\n"
        "import src.shared.python.body_part_viz.inertia_parity"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
