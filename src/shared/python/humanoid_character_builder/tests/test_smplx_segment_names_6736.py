"""SMPL-X segmentation must emit registry segment names (#6697/#6696 port).

Ports the Tools synthetic-segment regressions: spine joints map to the
registered lumbar/thorax segments (never the unregistered ``torso``),
the height fallback splits the former torso band, and the standalone
SMPL-X module's fallbacks delegate to the primitive backend instead of
re-entering itself.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

pytestmark = pytest.mark.unit

OUTPUT = Path("synthetic-output")
VISUAL = OUTPUT / "visual"
COLLISION = OUTPUT / "collision"
MODEL = Path("synthetic-model")


def _backends() -> tuple[object, ...]:
    from src.shared.python.humanoid_character_builder.generators import (
        _mesh_smplx,
        mesh_generator_smplx,
    )

    return (
        _mesh_smplx.SMPLXMeshGenerator(model_path=MODEL),
        mesh_generator_smplx.PrimitiveMeshGenerator(model_path=MODEL),
    )


def _params() -> object:
    from humanoid_character_builder.core.body_parameters import BodyParameters

    return BodyParameters(height_m=2.0, mass_kg=70.0)


def _tensor(array: np.ndarray) -> Mock:
    tensor = Mock()
    tensor.detach.return_value = tensor
    tensor.cpu.return_value = tensor
    tensor.numpy.return_value = array
    return tensor


def test_spine_joints_map_to_registered_lumbar_and_thorax() -> None:
    """Joint mapping values are registry segments; 3/6/9 are lumbar/thorax."""
    from src.shared.python.humanoid_character_builder.core import (
        segment_definitions,
    )

    for backend in _backends():
        mapping = backend._SMPLX_JOINT_TO_SEGMENT  # type: ignore[attr-defined]
        assert set(mapping.values()) <= set(segment_definitions.HUMANOID_SEGMENTS)
        assert mapping[3] == "lumbar"
        assert mapping[6] == "thorax"
        assert mapping[9] == "thorax"
        assert "torso" not in mapping.values()


def test_joint3_group_exports_as_lumbar() -> None:
    """Ten joint-3 vertices with one incident face succeed as lumbar."""
    from src.shared.python.humanoid_character_builder.generators import (
        mesh_generator_smplx,
    )

    backend = mesh_generator_smplx.PrimitiveMeshGenerator(model_path=MODEL)
    weights = np.zeros((10, 22))
    weights[:, 3] = 1.0
    model = SimpleNamespace(lbs_weights=_tensor(weights))
    mesh = Mock(faces=np.array([[0, 1, 2]]))
    submesh = Mock()
    mesh.submesh.return_value = submesh

    result = backend._segment_smplx_mesh(mesh, model, VISUAL, COLLISION, _params())

    assert result.success
    assert result.vertex_groups == {"lumbar": list(range(10))}
    assert result.mesh_paths["lumbar"] == VISUAL / "lumbar.stl"


def test_fallback_z_segmentation_splits_lumbar_and_thorax() -> None:
    """Height fallback emits lumbar/thorax within the former torso band."""
    for backend in _backends():
        mesh = Mock()
        # Y spans 3..13: lumbar (0.55-0.66) is 8.5-9.6, thorax (0.66-0.80) 9.6-11.0.
        mesh.bounds = np.array([[-1, 3, 0], [1, 13, 1]])
        mesh.vertices = np.repeat(
            [[0, 9.0, 0], [0, 10.0, 0], [0, 12.5, 0]],
            [10, 10, 10],
            axis=0,
        )
        mesh.faces = np.array([[0, 1, 2], [10, 11, 12]])
        lumbar, thorax = Mock(), Mock()
        mesh.submesh.side_effect = [lumbar, thorax]

        result = backend._fallback_z_segmentation(  # type: ignore[attr-defined]
            mesh, VISUAL, COLLISION, _params()
        )

        assert result.success
        assert set(result.mesh_paths) == {"lumbar", "thorax"}


def test_fallbacks_delegate_to_the_primitive_backend() -> None:
    """Missing model and creation failure use the primitive generator (#6696)."""
    from src.shared.python.humanoid_character_builder.generators import (
        _primitive_generator,
        mesh_generator_smplx,
    )

    backend = mesh_generator_smplx.PrimitiveMeshGenerator(model_path=MODEL)
    expected = mesh_generator_smplx.GeneratedMeshResult(success=True)
    params = _params()
    doubles = {"smplx": Mock(), "torch": Mock(), "trimesh": Mock()}
    with (
        patch.dict(sys.modules, doubles),
        patch.object(backend, "_find_model_path", return_value=None) as lookup,
        patch.object(
            _primitive_generator.PrimitiveMeshGenerator,
            "generate",
            return_value=expected,
        ) as primitive_generate,
    ):
        result = backend.generate(params, OUTPUT)

    assert result is expected
    lookup.assert_called_once_with()
    primitive_generate.assert_called_once_with(params, OUTPUT)
