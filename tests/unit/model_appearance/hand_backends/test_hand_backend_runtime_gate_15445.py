"""Every shipping hand backend gates its result through ``grip-hand-frame-v1`` (#15445).

``procedural_skin`` already refused a non-conforming mesh at build time; the
Shadow and skinned human backends were held to the contract only by the
conformance suite, so a production build could ship a mesh that violated it.
These tests pin the runtime gate at each backend's shipping seam.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.grip_spec import GripSpec
from src.shared.python.grip_spec.shaft_roll import resolved_shaft_roll_deg
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends import (
    HandSide,
    HandVisualResult,
    build_hand_visual,
)
from src.shared.python.model_appearance.hand_backends import (
    frame_contract as fc,
)
from src.shared.python.model_appearance.hand_backends import (
    procedural_skin,
    shadow,
    skinned_human,
)

pytestmark = pytest.mark.unit
GRIP_RADIUS_M, SHAFT_ROLL_DEG = 0.012, 22.5
GATED_MODULES = {
    "procedural_skin": procedural_skin,
    "shadow": shadow,
    "skinned_human": skinned_human,
}


def _rolled_spec(side: HandSide) -> GripSpec:
    spec = GripSpec.legacy(handedness="left")
    return replace(
        spec, **{side: replace(getattr(spec, side), shaft_roll_deg=SHAFT_ROLL_DEG)}
    )


def _tet_result(backend: str = "b") -> HandVisualResult:
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return HandVisualResult(
        backend=backend,
        side="lead",
        mesh=Mesh(verts, faces),
        skin_rgb=(0.8, 0.6, 0.5),
        grip_radius_m=GRIP_RADIUS_M,
    )


def test_gate_hand_visual_returns_the_spec_for_a_conforming_result() -> None:
    """Postcondition: the returned spec declares the grip spec's handedness."""
    result = _tet_result()
    spec = fc.gate_hand_visual(
        result, GripSpec.legacy(handedness="left"), result.mesh.vertices
    )
    assert spec.schema_version == fc.SCHEMA_VERSION
    assert spec.handedness == "left"


def test_gate_hand_visual_rejects_a_roll_applied_twice() -> None:
    """The gate binds the result to the unrolled mesh, not to itself."""
    result = _tet_result()
    grip = _rolled_spec("lead")
    deg = resolved_shaft_roll_deg(grip, "lead")
    rot = fc.apply_shaft_roll(np.eye(3), fc.APPEARANCE_GRIP_SHAFT_AXIS, deg)[:3, :3]
    rest = result.mesh.vertices
    rolled_twice = replace(result, mesh=Mesh(rest @ (rot @ rot).T, result.mesh.faces))
    with pytest.raises(AssertionError, match="double-applied"):
        fc.gate_hand_visual(rolled_twice, grip, rest)


def test_gate_hand_visual_rejects_an_inside_out_mesh() -> None:
    """A mesh with inverted winding fails the integrity half of the gate."""
    result = _tet_result()
    flipped = replace(
        result, mesh=Mesh(result.mesh.vertices, result.mesh.faces[:, ::-1].copy())
    )
    with pytest.raises(ValueError, match="signed volume"):
        fc.gate_hand_visual(flipped, GripSpec.legacy(), flipped.mesh.vertices)


@pytest.mark.parametrize("backend", sorted(GATED_MODULES))
def test_backend_gates_its_shipping_result(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each backend hands its own result and grip spec to the shared gate once."""
    module = GATED_MODULES[backend]
    seen: list[tuple[str, str, str]] = []
    real = fc.gate_hand_visual

    def spy(
        result: HandVisualResult, grip_spec: GripSpec, rest_vertices: object
    ) -> fc.GripHandFrameSpec:
        seen.append((result.backend, result.side, grip_spec.handedness))
        return real(result, grip_spec, rest_vertices)

    monkeypatch.setattr(module, "gate_hand_visual", spy)
    res = build_hand_visual(
        _rolled_spec("trail"), "trail", grip_radius_m=GRIP_RADIUS_M, backend=backend
    )
    assert seen == [(backend, "trail", "left")]
    assert res.backend == backend


@pytest.mark.parametrize("backend", ["shadow", "skinned_human"])
def test_backend_refuses_to_ship_a_double_applied_roll(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backend that rolls by the wrong angle raises instead of shipping."""
    module = GATED_MODULES[backend]
    real = module.resolved_shaft_roll_deg
    monkeypatch.setattr(
        module,
        "resolved_shaft_roll_deg",
        lambda spec, side: 2.0 * real(spec, side),
    )
    with pytest.raises(AssertionError, match="double-applied"):
        build_hand_visual(
            _rolled_spec("lead"), "lead", grip_radius_m=GRIP_RADIUS_M, backend=backend
        )


def test_drop_degenerate_faces_removes_only_slivers_the_gate_rejects() -> None:
    """A collinear sliver is culled; every face with area is kept in order."""
    tet = _tet_result().mesh
    verts = np.vstack([tet.vertices, [[0.5, 0.0, 0.0]]])
    sliver = np.array([[0, 1, 4]])
    faces = np.vstack([tet.faces, sliver])
    assert not fc.validate_mesh_integrity(verts, faces).is_valid
    kept = fc.drop_degenerate_faces(verts, faces)
    np.testing.assert_array_equal(kept, tet.faces)
    assert fc.validate_mesh_integrity(verts, kept).is_valid


def test_shadow_robot_shell_debug_mode_passes_the_gate() -> None:
    """The ``robot_shell`` debug fallback ships through the gate (#15445).

    Menagerie's STL assets carry zero-area sliver triangles that the gate's
    degenerate-face check rejects, so the shell culls them before shipping.
    """
    cfg = replace(shadow.visual_settings(), skin_mode="robot_shell")
    res = shadow.build_hand_visual(
        GripSpec.legacy(), "lead", None, grip_radius_m=GRIP_RADIUS_M, settings=cfg
    )
    report = fc.validate_mesh_integrity(res.mesh.vertices, res.mesh.faces)
    assert report.degenerate_face_count == 0
