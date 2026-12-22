"""Shape-basis transfer onto the canonical head: exactness, masking, refusals
(#16719). No mocks: the pinned CC0 head carries every source mesh used here.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance import face_basis_transfer
from src.shared.python.model_appearance.face_basis_transfer import (
    bind_to_surface,
    transfer_face_basis,
)
from src.shared.python.model_appearance.face_fit import fit_face_identity
from src.shared.python.model_appearance.face_provenance import copyleft_imports
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.head_identity import face_weights
from src.shared.python.model_appearance.head_mesh import load_head_asset

pytestmark = pytest.mark.unit

TRIANGLE = Mesh(
    np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    np.array([[0, 1, 2]]),
)


@pytest.fixture(scope="module")
def skin() -> Mesh:
    return load_head_asset().skin


@pytest.fixture(scope="module")
def index(skin: Mesh) -> np.ndarray:
    """Face landmarks spanning full, partial and zero (sealed) authority."""
    weights = face_weights(skin.vertices)
    full = np.flatnonzero((weights == 1.0) & (skin.vertices[:, 0] > 0.15))
    partial = np.flatnonzero((weights > 0.0) & (weights < 1.0))
    sealed = np.flatnonzero(weights == 0.0)
    return np.concatenate([full[:: len(full) // 24][:24], partial[:6], sealed[:3]])


@pytest.fixture(scope="module")
def retopologised(skin: Mesh) -> Mesh:
    """The same surface under another topology: each face split at its centroid."""
    count = len(skin.vertices)
    centre = count + np.arange(len(skin.faces))
    a, b, c = skin.faces.T
    faces = np.concatenate(
        [np.stack(t, axis=1) for t in ((a, b, centre), (b, c, centre), (c, a, centre))]
    )
    centroids = skin.vertices[skin.faces].mean(axis=1)
    order = np.random.default_rng(16719).permutation(count + len(centroids))
    rank = np.argsort(order)
    return Mesh(np.vstack([skin.vertices, centroids])[order], rank[faces])


def _targets(points: np.ndarray, columns: int) -> np.ndarray:
    """Affine displacement fields, which barycentric transfer reproduces exactly."""
    rng = np.random.default_rng(columns)
    slope = rng.uniform(-0.02, 0.02, (3, 3, columns))
    return np.einsum("va,abk->vbk", points, slope) + rng.uniform(-0.01, 0.01, columns)


@pytest.mark.parametrize(
    ("point", "weights", "gap"),
    [
        ((0.25, 0.25, 0.5), (0.5, 0.25, 0.25), 0.5),  # over the interior
        ((0.5, -1.0, 0.0), (0.5, 0.5, 0.0), 1.0),  # off an edge
        ((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0),  # past a corner
        ((1.0, 1.0, 0.0), (0.0, 0.5, 0.5), 0.5**0.5),  # off the hypotenuse
    ],
)
def test_closest_point_covers_every_triangle_region(point, weights, gap) -> None:
    binding = bind_to_surface(TRIANGLE, np.array([point]))
    assert np.allclose(binding.weights, [weights], atol=1e-12)
    assert binding.gaps == pytest.approx([gap])


def test_degenerate_source_triangle_still_binds_to_its_edges() -> None:
    sliver = Mesh(np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0]]), TRIANGLE.faces)
    binding = bind_to_surface(sliver, np.array([[0.5, 0.0, 0.2]]))
    assert np.isfinite(binding.weights).all()
    assert binding.gaps == pytest.approx([0.2])


def test_binding_selects_the_face_and_region_of_a_non_square_distance_table() -> None:
    """Six faces by four regions: a transposed (face, region) index would misbind."""
    corners = np.arange(6.0)[:, None, None] * [3.0, 0.0, 0.0] + TRIANGLE.vertices
    strip = Mesh(corners.reshape(-1, 3), np.arange(18).reshape(6, 3))
    binding = bind_to_surface(strip, [[15.5, -1.0, 0.0], [3.25, 0.25, 0.5]])
    assert binding.vertices.tolist() == [[15, 16, 17], [3, 4, 5]]
    assert np.allclose(binding.weights, [[0.5, 0.5, 0.0], [0.5, 0.25, 0.25]])
    assert binding.gaps == pytest.approx([1.0, 0.5])


def test_transfer_is_exact_masked_and_topology_independent(
    skin, index, retopologised
) -> None:
    basis = transfer_face_basis(
        retopologised,
        _targets(retopologised.vertices, 4),
        _targets(retopologised.vertices, 2),
        skin.vertices,
        index,
    )
    weights = face_weights(skin.vertices)[index][:, None, None]
    points = skin.vertices[index]
    assert np.allclose(basis.identity, _targets(points, 4) * weights, atol=1e-12)
    assert np.allclose(basis.expression, _targets(points, 2) * weights, atol=1e-12)
    assert np.all(basis.identity[weights[:, 0, 0] == 0.0] == 0.0)
    assert np.array_equal(basis.bind, skin.vertices)


def test_transferred_basis_recovers_a_shared_identity(
    skin, index, retopologised
) -> None:
    basis = transfer_face_basis(
        retopologised,
        _targets(retopologised.vertices, 3),
        np.zeros((len(retopologised.vertices), 3, 0)),
        skin.vertices,
        index,
    )
    truth = np.array([0.4, -0.3, 0.2])
    view = skin.vertices[index] + basis.identity @ truth
    fit = fit_face_identity(basis, [view, view])
    assert np.allclose(fit.coefficients, truth, atol=1e-6)
    assert not fit.clamped


def test_misaligned_source_is_refused_not_transferred(skin, index) -> None:
    metres = Mesh(skin.vertices * 0.2429, skin.faces)
    targets = _targets(metres.vertices, 1)
    with pytest.raises(ValueError, match="aligned"):
        transfer_face_basis(metres, targets, targets, skin.vertices, index)


def test_only_landmarks_with_authority_must_lie_near_the_source(skin, index) -> None:
    """A source face patch without ears or scalp is still a usable basis."""
    weights = face_weights(skin.vertices)
    patch = Mesh(skin.vertices, skin.faces[(weights[skin.faces] > 0.0).any(axis=1)])
    far = np.append(index, np.argmax(skin.vertices[:, 2]))
    targets = _targets(patch.vertices, 1)
    basis = transfer_face_basis(patch, targets, targets, skin.vertices, far)
    assert np.all(basis.identity[-1] == 0.0)


def test_malformed_inputs_are_refused(skin, index) -> None:
    good = _targets(skin.vertices, 1)
    bad = good.copy()
    bad[0, 0, 0] = np.nan
    for targets in (good[:-1], good[:, :, 0], bad):
        with pytest.raises(ValueError, match="identity targets"):
            transfer_face_basis(skin, targets, good, skin.vertices, index)
    for gap in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="max_gap"):
            transfer_face_basis(skin, good, good, skin.vertices, index, max_gap=gap)
    for faces in (np.zeros((0, 3), int), np.array([[0, 1, 9]]), np.array([[0, 1, -1]])):
        with pytest.raises(ValueError, match="source faces"):
            bind_to_surface(Mesh(TRIANGLE.vertices, faces), np.zeros((1, 3)))


def test_transfer_module_imports_no_copyleft_code() -> None:
    assert copyleft_imports(Path(face_basis_transfer.__file__)) == []


# Only numpy and this package are followed, so other installed packages' own
# typing errors cannot decide the result.
MYPY_CONFIG = """\
[mypy]
python_version = 3.11
namespace_packages = True
explicit_package_bases = True
ignore_missing_imports = True
check_untyped_defs = True
follow_imports = skip
[mypy-numpy.*,src.shared.python.model_appearance.*]
follow_imports = silent
"""


@pytest.mark.timeout(180)  # a cold mypy cache parses the numpy stubs
def test_transfer_module_type_checks_against_the_numpy_stubs(tmp_path) -> None:
    """The pre-push mypy hook must not block pushes on this file (#17062)."""
    pytest.importorskip("mypy")
    config = tmp_path / "mypy.ini"
    config.write_text(MYPY_CONFIG, encoding="utf-8")
    root = Path(__file__).resolve().parents[3]
    module = Path(face_basis_transfer.__file__).resolve().relative_to(root)
    command = [sys.executable, "-m", "mypy", "--config-file", str(config)]
    result = subprocess.run(
        [*command, "--cache-dir", str(tmp_path / "cache"), str(module)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=170,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
