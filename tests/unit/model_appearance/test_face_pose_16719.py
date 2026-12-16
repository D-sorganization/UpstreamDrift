"""Per-photo pose stage: exact similarity recovery, rigid anchoring, occlusion,
fail-closed contracts, mirror refusal, determinism and the end-to-end
pose -> fit recovery (#16719). No mocks: pinned head asset, real morph basis,
seeded synthetic camera poses of known identities.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance import face_pose
from src.shared.python.model_appearance.face_fit import (
    FaceBasis,
    fit_face_identity,
    morph_basis,
)
from src.shared.python.model_appearance.face_pose import (
    MIN_ANCHORS,
    PoseAlignment,
    align_view,
    basis_reach,
    estimate_pose,
    rigid_anchor_rows,
)
from src.shared.python.model_appearance.head_identity import (
    IdentityBoundary,
    face_weights,
)
from src.shared.python.model_appearance.head_mesh import load_head_asset

pytestmark = pytest.mark.unit

BOX = IdentityBoundary()
N_VIEWS = 5
# A detector reports pixels; a head length here spans a few hundred of them.
PIXELS_PER_HEAD_LENGTH = 312.5


@pytest.fixture(scope="module")
def bind() -> np.ndarray:
    """Skin vertices of the pinned CC0 canonical head."""
    return load_head_asset().skin.vertices


@pytest.fixture(scope="module")
def basis(bind) -> FaceBasis:
    """Face core rows plus sealed rows spread over hairline, ears and neck."""
    weights = face_weights(bind, BOX)
    core = np.flatnonzero(weights == 1.0)
    core = core[(bind[core][:, 0] > 0.15) & (bind[core][:, 2] < 0.58)]
    core = core[:: max(1, len(core) // 48)][:48]
    sealed = np.flatnonzero(weights == 0.0)
    sealed = sealed[:: max(1, len(sealed) // 12)][:12]
    return morph_basis(bind, np.concatenate([core, sealed]))


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """A seeded proper rotation (QR of a Gaussian, sign-fixed)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _camera(rng: np.random.Generator) -> tuple[np.ndarray, float, np.ndarray]:
    scale = PIXELS_PER_HEAD_LENGTH * rng.uniform(0.6, 1.4)
    return _rotation(rng), scale, rng.uniform(-400.0, 400.0, 3)


def _to_photo(canonical: np.ndarray, rotation, scale, shift) -> np.ndarray:
    """Canonical-frame points as a posed detector would report them."""
    return ((canonical - shift) @ rotation) / scale


def _face(basis: FaceBasis, rng: np.random.Generator):
    c = rng.uniform(-0.5, 0.5, basis.identity.shape[2])
    s = rng.uniform(-0.5, 0.5, (N_VIEWS, basis.expression.shape[2]))
    base = basis.bind[basis.vertex_indices]
    views = [
        base + basis.identity @ c + basis.expression @ s[v] for v in range(N_VIEWS)
    ]
    return c, s, views


def test_rigid_rows_are_exactly_the_rows_no_column_moves(basis) -> None:
    reach = basis_reach(basis)
    rows = rigid_anchor_rows(basis)
    sealed = face_weights(basis.bind, BOX)[basis.vertex_indices] == 0.0
    assert len(rows) >= MIN_ANCHORS
    assert np.array_equal(rows, np.flatnonzero(reach == 0.0))
    assert np.all(sealed[rows])
    assert np.all(reach[~sealed] > 0.0)
    assert np.all(basis.identity[rows] == 0.0) and np.all(basis.expression[rows] == 0.0)


def test_alignment_recovers_the_canonical_view_exactly(basis) -> None:
    rng = np.random.default_rng(16719)
    _, _, views = _face(basis, rng)
    rotation, scale, shift = _camera(rng)
    aligned, pose = align_view(basis, _to_photo(views[0], rotation, scale, shift))
    assert np.allclose(aligned, views[0], atol=1e-10)
    assert np.allclose(pose.rotation, rotation, atol=1e-12)
    assert pose.scale == pytest.approx(scale, rel=1e-12)
    assert np.allclose(pose.translation, shift, atol=1e-9)
    assert pose.anchor_rms == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.det(pose.rotation) == pytest.approx(1.0, abs=1e-12)


def test_identity_cannot_leak_into_the_pose(basis) -> None:
    """A strong face shape changes nothing about the rigid-anchor pose."""
    rng = np.random.default_rng(7)
    rotation, scale, shift = _camera(rng)
    base = basis.bind[basis.vertex_indices]
    wide = base + basis.identity @ np.ones(basis.identity.shape[2])
    _, plain = align_view(basis, _to_photo(base, rotation, scale, shift))
    _, shaped = align_view(basis, _to_photo(wide, rotation, scale, shift))
    assert shaped.scale == pytest.approx(plain.scale, rel=1e-12)
    assert np.allclose(shaped.rotation, plain.rotation, atol=1e-12)
    assert np.allclose(shaped.translation, plain.translation, atol=1e-9)


def test_movable_anchors_are_refused_unless_a_reach_is_named(basis) -> None:
    rng = np.random.default_rng(11)
    rotation, scale, shift = _camera(rng)
    photo = _to_photo(basis.bind[basis.vertex_indices], rotation, scale, shift)
    reach = basis_reach(basis)
    movable = np.flatnonzero(reach > 0.0)[:6]
    with pytest.raises(ValueError, match="max_anchor_reach"):
        align_view(basis, photo, movable)
    aligned, pose = align_view(
        basis, photo, movable, max_anchor_reach=float(reach[movable].max())
    )
    assert np.array_equal(pose.anchor_rows, movable)
    assert np.allclose(aligned, basis.bind[basis.vertex_indices], atol=1e-10)


def test_occluded_rows_stay_occluded_and_anchors_skip_them(basis) -> None:
    rng = np.random.default_rng(23)
    _, _, views = _face(basis, rng)
    rotation, scale, shift = _camera(rng)
    photo = _to_photo(views[1], rotation, scale, shift)
    rigid = rigid_anchor_rows(basis)
    hidden = np.concatenate([rigid[:2], [0, 5]])
    photo[hidden] = np.nan
    photo[3, 1] = np.inf
    aligned, pose = align_view(basis, photo)
    lost = np.zeros(len(photo), dtype=bool)
    lost[hidden] = True
    lost[3] = True
    assert np.all(np.isnan(aligned[lost]))
    assert np.allclose(aligned[~lost], views[1][~lost], atol=1e-10)
    assert not np.isin(rigid[:2], pose.anchor_rows).any()
    assert len(pose.anchor_rows) == len(rigid) - 2


def test_too_few_or_collinear_anchors_fail_closed() -> None:
    reference = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    with pytest.raises(ValueError, match="visible positive-weight anchors"):
        estimate_pose(reference, reference, [0, 1])
    with pytest.raises(ValueError, match="visible positive-weight anchors"):
        estimate_pose(reference, reference, [0, 1, 2], weights=[1.0, 1.0, 0.0, 1.0])
    line = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5, 5, 5]])
    with pytest.raises(ValueError, match="collinear"):
        estimate_pose(line, reference, [0, 1, 2])
    with pytest.raises(ValueError, match="collinear"):
        estimate_pose(reference, line, [0, 1, 2])
    pose = estimate_pose(reference, reference, [0, 1, 2])
    assert pose.scale == pytest.approx(1.0) and pose.anchor_rms < 1e-12


def test_coplanar_anchors_still_give_the_unique_proper_rotation() -> None:
    """Flat anchors leave the SVD's third axis free; the pose must stay proper."""
    rng = np.random.default_rng(3)
    flat = np.column_stack([rng.normal(size=(6, 2)), np.zeros(6)])
    for _ in range(20):
        rotation, scale, shift = _camera(rng)
        pose = estimate_pose(_to_photo(flat, rotation, scale, shift), flat, range(6))
        assert np.linalg.det(pose.rotation) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(pose.rotation, rotation, atol=1e-9)
        assert pose.anchor_rms < 1e-10


def test_a_mirrored_photo_is_refused(basis) -> None:
    rng = np.random.default_rng(31)
    rotation, scale, shift = _camera(rng)
    photo = _to_photo(basis.bind[basis.vertex_indices], rotation, scale, shift)
    with pytest.raises(ValueError, match="mirrored"):
        align_view(basis, photo * np.array([1.0, -1.0, 1.0]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"photo": np.zeros((4, 2))}, "shape"),
        ({"weights": [1.0, 1.0, np.nan, 1.0]}, "finite"),
        ({"weights": [1.0, -1.0, 1.0, 1.0]}, "non-negative"),
        ({"weights": [1.0, 1.0]}, "shape"),
        ({"anchor_rows": [0, 0, 1]}, "unique"),
        ({"anchor_rows": [0, 1, 9]}, "in-range"),
        ({"reference": np.full((4, 3), np.nan)}, "reference landmarks must be"),
        ({"collinear_tolerance": 0.0}, "collinear_tolerance"),
    ],
)
def test_estimate_pose_preconditions(kwargs, message) -> None:
    eye = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    call = {"photo": eye, "reference": eye, "anchor_rows": [0, 1, 2, 3]}
    call.update(kwargs)
    with pytest.raises(ValueError, match=message):
        estimate_pose(**call)


def test_pose_record_and_align_view_contracts(basis) -> None:
    with pytest.raises(ValueError, match="proper"):
        PoseAlignment(np.diag([1.0, 1.0, -1.0]), 1.0, np.zeros(3), [0], 0.0)
    with pytest.raises(ValueError, match="orthonormal"):
        PoseAlignment(2.0 * np.eye(3), 1.0, np.zeros(3), [0], 0.0)
    with pytest.raises(ValueError, match="scale"):
        PoseAlignment(np.eye(3), 0.0, np.zeros(3), [0], 0.0)
    with pytest.raises(ValueError, match="max_anchor_reach"):
        align_view(basis, basis.bind[basis.vertex_indices], max_anchor_reach=-1.0)
    with pytest.raises(ValueError, match="max_reach"):
        rigid_anchor_rows(basis, float("nan"))


def test_alignment_is_bitwise_repeatable(basis) -> None:
    rng = np.random.default_rng(5)
    _, _, views = _face(basis, rng)
    photo = _to_photo(views[2], *_camera(rng))
    first, pose_a = align_view(basis, photo)
    second, pose_b = align_view(basis, photo.copy())
    assert np.array_equal(first, second)
    assert np.array_equal(pose_a.rotation, pose_b.rotation)
    assert pose_a.scale == pose_b.scale


def test_posed_photos_through_pose_then_fit_recover_the_face(basis) -> None:
    """End to end: N differently posed, partly occluded photos of one face."""
    rng = np.random.default_rng(16719)
    c, s, views = _face(basis, rng)
    aligned = []
    for view in views:
        photo = _to_photo(view, *_camera(rng))
        photo[rng.choice(len(photo), 3, replace=False)] = np.nan
        canonical, pose = align_view(basis, photo)
        assert pose.anchor_rms < 1e-10
        aligned.append(canonical)
    fit = fit_face_identity(basis, aligned)
    assert np.allclose(fit.coefficients, c, rtol=1e-4, atol=1e-5)
    assert np.allclose(fit.view_expression, s, rtol=1e-4, atol=1e-5)
    assert np.all(fit.view_rms < 1e-8)
    assert not fit.clamped


def test_pose_stage_imports_no_detector_or_copyleft_code() -> None:
    tree = ast.parse(Path(face_pose.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= {"__future__", "math", "dataclasses", "typing", "numpy", "src"}
