"""Shared frame contract, roll ownership, and immutable buffer conformance (#15445)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.core.handedness import Handedness
from src.shared.python.grip_spec import GripSpec
from src.shared.python.grip_spec.shaft_roll import resolved_shaft_roll_deg
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends import (
    HandSide,
    HandVisualResult,
    build_hand_visual,
    list_hand_visual_backends,
)
from src.shared.python.model_appearance.hand_backends.frame_contract import (
    SCHEMA_VERSION,
    GripHandFrameSpec,
    ImmutableRestBuffers,
    MeshIntegrityReport,
    assert_single_application_shaft_roll,
    build_backend_frame_contract,
    freeze_rest_buffers,
    validate_mesh_integrity,
)

from src.shared.python.model_appearance.hand_backends.myohand import (
    mirror_y_vertices,
)

pytestmark = pytest.mark.unit
GRIP_RADIUS_M, SHAFT_ROLL_DEG, ROLL_ATOL_M = 0.012, 22.5, 1e-6
SIDES: tuple[HandSide, ...] = ("lead", "trail")
HANDEDNESS: tuple[Handedness, ...] = ("right", "left")
PAIR_CASES: tuple[tuple[Handedness, HandSide], ...] = tuple(
    (h, s) for h in HANDEDNESS for s in SIDES
)
BACKENDS: tuple[str, ...] = list_hand_visual_backends(include_disabled=True)
#: Backends that must always be collected. ``myohand`` is excluded because
#: ``myohand.register()`` returns early without its vendored myo_sim assets,
#: so its presence is an environment property, not a conformance result.
REQUIRED_BACKENDS: frozenset[str] = frozenset(
    {"procedural_skin", "shadow", "skinned_human"}
)
BuiltCache = dict[tuple[str, Handedness, HandSide, float], HandVisualResult]


def test_backend_floor_is_asserted() -> None:
    """A registry regression that drops a backend must fail, not shrink silently."""
    assert set(BACKENDS) >= REQUIRED_BACKENDS, (
        f"missing backends {sorted(REQUIRED_BACKENDS - set(BACKENDS))}; "
        f"collected {BACKENDS}"
    )
    optional = set(BACKENDS) - REQUIRED_BACKENDS
    assert optional <= {"myohand"}, f"unexpected backend(s) {sorted(optional)}"


def _tet() -> Mesh:
    """Return a closed outward-wound tetrahedron mesh for contract tests."""
    v = np.array(
        [
            [0.01, 0.01, -0.02],
            [0.05, 0.01, -0.02],
            [0.01, 0.06, -0.02],
            [0.01, 0.01, 0.04],
        ]
    )
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    return Mesh(v, f)


def _assert_readonly(buf: ImmutableRestBuffers) -> None:
    """Assert vertex and face buffers reject in-place writes with ValueError."""
    assert not buf.vertices.flags.writeable and not buf.faces.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        buf.vertices[0, 0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        buf.faces[0, 0] = 0


def _with_roll(spec: GripSpec, side: HandSide, deg: float) -> GripSpec:
    """Return a copy of ``spec`` with ``shaft_roll_deg`` updated for ``side``."""
    return replace(spec, **{side: replace(getattr(spec, side), shaft_roll_deg=deg)})


@pytest.fixture(scope="module")
def built_results() -> BuiltCache:
    """Cache built hand visuals per (backend, handedness, side, roll_deg) for speed."""
    cache: BuiltCache = {}
    for name in BACKENDS:
        for hand in HANDEDNESS:
            base = GripSpec.legacy(handedness=hand)
            for side in SIDES:
                for deg, sp in (
                    (0.0, base),
                    (SHAFT_ROLL_DEG, _with_roll(base, side, SHAFT_ROLL_DEG)),
                ):
                    cache[(name, hand, side, deg)] = build_hand_visual(
                        sp, side, grip_radius_m=GRIP_RADIUS_M, backend=name
                    )
    return cache


def test_frame_spec_defaults_and_validation() -> None:
    """Verify GripHandFrameSpec defaults and right-handed/handedness guards."""
    spec = GripHandFrameSpec(handedness="right")
    assert spec.schema_version == SCHEMA_VERSION == "grip-hand-frame-v1"
    assert spec.origin == "grip_center_at_z0" and spec.units == "m"
    assert spec.axes == ("+x_face_normal", "+y_cross_grip", "+z_to_butt")
    assert spec.roll_ownership == "single_application_per_hand"
    assert GripHandFrameSpec(handedness="left").handedness == "left"
    with pytest.raises(ValueError, match="handedness"):
        GripHandFrameSpec(handedness="ambidextrous")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="right-handed"):
        GripHandFrameSpec(axes=("-x_face_normal", "+y_cross_grip", "+z_to_butt"))
    with pytest.raises(ValueError, match="schema_version"):
        GripHandFrameSpec(schema_version="grip-hand-frame-v0")


def test_freeze_rest_buffers_makes_readonly_and_fails_closed() -> None:
    """Verify freeze_rest_buffers creates read-only copies and rejects bad inputs."""
    tet = _tet()
    ov, of = tet.vertices.copy(), tet.faces.copy()
    frozen = freeze_rest_buffers(ov, of)
    assert isinstance(frozen, ImmutableRestBuffers)
    assert ov.flags.writeable and of.flags.writeable
    _assert_readonly(frozen)
    for bv, bf in [
        (np.empty((0, 3)), of),
        (np.array([[0.0, np.nan, 0.0]]), np.array([[0, 0, 0]])),
        (ov, np.array([[0, 1, 999]], dtype=np.int64)),
        (ov, np.array([[0, 1, -1]], dtype=np.int64)),
        (ov, np.array([[0.0, 1.0, 2.0]], dtype=np.float64)),
    ]:
        with pytest.raises(ValueError):
            freeze_rest_buffers(bv, bf)


def test_validate_mesh_integrity_detects_winding_degenerates_and_inversion() -> None:
    """Verify MeshIntegrityReport checks finite vertices, indices, and winding."""
    tet = _tet()
    ok = validate_mesh_integrity(tet.vertices, tet.faces)
    assert isinstance(ok, MeshIntegrityReport) and ok.is_valid
    assert ok.signed_volume > 0.0 and ok.mean_outward_dot > 0.0 and ok.violations == ()
    inverted = validate_mesh_integrity(tet.vertices, tet.faces[:, ::-1])
    assert not inverted.is_valid and inverted.signed_volume < 0.0
    degen = validate_mesh_integrity(
        tet.vertices, np.vstack([tet.faces, np.array([[0, 0, 1]], dtype=np.int64)])
    )
    assert not degen.is_valid and degen.degenerate_face_count >= 1


def test_mesh_integrity_cannot_identify_anatomical_side() -> None:
    """Mirror-and-rewind is geometry-indistinguishable, so no handedness is inferred.

    This repo builds a left hand by negating y *and* reversing winding
    (``myohand.mirror_y_vertices``), which preserves both signed volume and
    the outward dot. The report therefore carries no ``handedness`` field and
    ``validate_mesh_integrity`` takes no handedness argument (#16033 review).
    """
    tet = _tet()
    left = mirror_y_vertices(tet)
    right_rep = validate_mesh_integrity(tet.vertices, tet.faces)
    left_rep = validate_mesh_integrity(left.vertices, left.faces)
    assert right_rep.is_valid and left_rep.is_valid
    assert left_rep.signed_volume == pytest.approx(right_rep.signed_volume, abs=1e-18)
    assert left_rep.mean_outward_dot == pytest.approx(
        right_rep.mean_outward_dot, abs=1e-18
    )
    assert not hasattr(left_rep, "handedness")
    with pytest.raises(TypeError, match="expected_handedness"):
        validate_mesh_integrity(tet.vertices, tet.faces, expected_handedness="left")


def test_assert_single_application_shaft_roll_catches_double_roll() -> None:
    """Verify single-application z-rotation passes and double-application fails."""
    verts, th = _tet().vertices, np.radians(SHAFT_ROLL_DEG)
    rot = np.array(
        [[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]]
    )
    once = verts @ rot.T
    assert_single_application_shaft_roll(verts, once, SHAFT_ROLL_DEG, atol=ROLL_ATOL_M)
    with pytest.raises(AssertionError, match="double-applied"):
        assert_single_application_shaft_roll(
            verts, once @ rot.T, SHAFT_ROLL_DEG, atol=ROLL_ATOL_M
        )


def test_build_backend_frame_contract_rejects_invalid_result() -> None:
    """Verify build_backend_frame_contract fails closed on invalid HandVisualResult."""
    tet = _tet()
    valid = HandVisualResult("b", "lead", tet, (0.5, 0.5, 0.5), GRIP_RADIUS_M)
    assert build_backend_frame_contract("b", valid).handedness == "right"
    with pytest.raises(ValueError):
        build_backend_frame_contract("other", valid)
    inv = Mesh(tet.vertices, tet.faces[:, ::-1])
    bad = HandVisualResult("b", "lead", inv, (0.5, 0.5, 0.5), GRIP_RADIUS_M)
    with pytest.raises(ValueError, match="signed volume"):
        build_backend_frame_contract("b", bad)
    with pytest.raises(ValueError):
        build_backend_frame_contract("b", "bad")  # type: ignore[arg-type]


def test_build_backend_frame_contract_validates_optional_vertex_normals() -> None:
    """The vertex_normals branch fires on populated results (#16033 dead-branch)."""
    tet = _tet()
    conforming = np.tile(
        np.array([0.0, 0.0, 1.0]) / np.linalg.norm([0.0, 0.0, 1.0]),
        (tet.vertices.shape[0], 1),
    )
    with_normals = replace(
        HandVisualResult("b", "lead", tet, (0.5, 0.5, 0.5), GRIP_RADIUS_M),
        vertex_normals=conforming,
    )
    assert (
        build_backend_frame_contract("b", with_normals).schema_version == SCHEMA_VERSION
    )
    for wrong in (
        conforming[:-1],  # one vertex short
        np.full_like(conforming, np.nan),
    ):
        broken = replace(
            HandVisualResult("b", "lead", tet, (0.5, 0.5, 0.5), GRIP_RADIUS_M),
            vertex_normals=wrong,
        )
        with pytest.raises(ValueError, match="vertex_normals"):
            build_backend_frame_contract("b", broken)


def test_procedural_skin_ships_results_through_the_frame_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The contract gates shipping code: every procedural_skin build runs it (#16033)."""
    import src.shared.python.model_appearance.hand_backends.procedural_skin as ps

    calls: list[tuple[str, HandSide]] = []
    real = ps.build_backend_frame_contract

    def spy(name: str, result: HandVisualResult, **kw: object) -> GripHandFrameSpec:
        calls.append((name, result.side))
        return real(name, result, **kw)

    monkeypatch.setattr(ps, "build_backend_frame_contract", spy)
    res = build_hand_visual(
        GripSpec.legacy(),
        "lead",
        grip_radius_m=GRIP_RADIUS_M,
        backend="procedural_skin",
    )
    assert calls == [("procedural_skin", "lead")]
    assert res.backend == "procedural_skin"


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize(("handedness", "side"), PAIR_CASES)
def test_registered_backend_frame_integrity_and_immutable_buffers(
    built_results: BuiltCache, backend_name: str, handedness: Handedness, side: HandSide
) -> None:
    """Verify frame contract, outward mesh integrity, and immutable buffers."""
    res = built_results[(backend_name, handedness, side, 0.0)]
    spec = build_backend_frame_contract(backend_name, res, handedness=handedness)
    assert spec.schema_version == SCHEMA_VERSION and spec.handedness == handedness
    report = validate_mesh_integrity(res.mesh.vertices, res.mesh.faces)
    assert report.is_valid, (
        f"{backend_name} ({handedness}, {side}): {report.violations}"
    )
    assert report.signed_volume > 0.0 and report.mean_outward_dot > 0.0
    _assert_readonly(freeze_rest_buffers(res.mesh.vertices, res.mesh.faces))
    if res.rest_asset is not None:
        _assert_readonly(
            freeze_rest_buffers(res.rest_asset.rest_vertices, res.rest_asset.faces)
        )


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_registered_backend_rejects_unsupported_side(backend_name: str) -> None:
    """Verify every registered backend raises ValueError on an unsupported side."""
    with pytest.raises(ValueError):
        build_hand_visual(
            GripSpec.legacy(),
            "center",
            grip_radius_m=GRIP_RADIUS_M,
            backend=backend_name,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize(("handedness", "side"), PAIR_CASES)
def test_registered_backend_single_application_shaft_roll(
    built_results: BuiltCache, backend_name: str, handedness: Handedness, side: HandSide
) -> None:
    """Verify per-hand shaft roll (#15138) is applied exactly once on all backends."""
    base = built_results[(backend_name, handedness, side, 0.0)]
    rolled = built_results[(backend_name, handedness, side, SHAFT_ROLL_DEG)]
    hand_spec = GripSpec.legacy(handedness=handedness)
    deg = resolved_shaft_roll_deg(_with_roll(hand_spec, side, SHAFT_ROLL_DEG), side)
    assert_single_application_shaft_roll(
        base.mesh.vertices, rolled.mesh.vertices, deg, atol=ROLL_ATOL_M
    )
    # Cross-hand leakage: rolling one hand must leave the other hand's geometry
    # untouched. The cache keys the rolled side and the built side together, so
    # the other hand has to be built from the side-rolled spec explicitly.
    other: HandSide = "trail" if side == "lead" else "lead"
    other_rolled = build_hand_visual(
        _with_roll(hand_spec, side, SHAFT_ROLL_DEG),
        other,
        grip_radius_m=GRIP_RADIUS_M,
        backend=backend_name,  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(
        other_rolled.mesh.vertices,
        built_results[(backend_name, handedness, other, 0.0)].mesh.vertices,
        atol=ROLL_ATOL_M,
    )
