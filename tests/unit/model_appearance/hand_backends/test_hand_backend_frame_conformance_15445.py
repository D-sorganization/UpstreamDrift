"""Shared frame contract, roll ownership, and immutable buffer conformance (#15445)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.core.handedness import Handedness
from src.shared.python.grip_spec import GripSpec
from src.shared.python.grip_spec.shaft_roll import (
    APPEARANCE_GRIP_SHAFT_AXIS,
    apply_shaft_roll,
    resolved_shaft_roll_deg,
)
from src.shared.python.model_appearance import club_assembly as ca
from src.shared.python.model_appearance import grip_hands as gh
from src.shared.python.model_appearance.grip_pose import DEFAULT_GRIP_POSE, Hand
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends import (
    HandSide,
    HandVisualResult,
    build_hand_visual,
    list_hand_visual_backends,
)
from src.shared.python.model_appearance.hand_backends.frame_contract import (
    CANONICAL_AXES,
    SCHEMA_VERSION,
    SINGLE_APPLICATION_ATOL_M,
    GripHandFrameSpec,
    ImmutableRestBuffers,
    MeshIntegrityReport,
    assert_single_application_shaft_roll,
    build_backend_frame_contract,
    freeze_rest_buffers,
    validate_mesh_integrity,
    verify_roll_ownership,
)

from src.shared.python.model_appearance.hand_backends.myohand import (
    mirror_y_vertices,
)

pytestmark = pytest.mark.unit
GRIP_RADIUS_M, SHAFT_ROLL_DEG = 0.012, 22.5
#: Same tolerance the shipping gate uses, so the suite cannot pass at a looser
#: bound than ``procedural_skin`` enforces (#16033 review, finding 3).
ROLL_ATOL_M = SINGLE_APPLICATION_ATOL_M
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
CaseKey = tuple[str, Handedness, HandSide, float]
BuiltCache = dict[CaseKey, HandVisualResult]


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


def build_case(key: CaseKey) -> HandVisualResult:
    """Build one (backend, handedness, side, roll_deg) hand visual.

    Precondition: ``key`` names a registered backend and a supported side.
    Postcondition: the roll is applied to ``key[2]`` only, so ``deg == 0.0`` is
    that case's unposed reference and ``deg != 0.0`` is the rolled one.
    """
    name, hand, side, deg = key
    base = GripSpec.legacy(handedness=hand)
    spec = base if deg == 0.0 else _with_roll(base, side, deg)
    return build_hand_visual(spec, side, grip_radius_m=GRIP_RADIUS_M, backend=name)


class _LazyBuiltCache(dict[CaseKey, HandVisualResult]):
    """Memoising mapping that builds a case the first time a test asks for it.

    The matrix is shared, but no single test may pay for all of it: pytest-timeout
    bounds each test individually and fixture setup counts against that bound.
    """

    def __init__(self, builder: Callable[[CaseKey], HandVisualResult]) -> None:
        super().__init__()
        self._builder = builder

    def __missing__(self, key: CaseKey) -> HandVisualResult:
        built = self._builder(key)
        self[key] = built
        return built


@pytest.fixture(scope="module")
def built_results() -> BuiltCache:
    """Share built hand visuals across the module, one case at a time."""
    return _LazyBuiltCache(build_case)


def test_case_cache_defers_each_build_until_it_is_requested() -> None:
    """A shared build cache must cost one test one case, not the whole matrix.

    ``pyproject.toml`` pins ``timeout = 60`` with ``timeout_method = "thread"``
    and that timer covers fixture *setup*, so a module-scoped fixture that builds
    every backend up front puts the whole MuJoCo solve inside a single test. The
    eager version measured 194.27 s of setup here (and is the slowest setup in the
    15,201-test CI shard at 43.54 s), so the suite cannot run at all inside the
    repo's own per-test budget on a developer machine.
    """
    seen: list[CaseKey] = []

    def builder(key: CaseKey) -> HandVisualResult:
        seen.append(key)
        return HandVisualResult(key[0], key[2], _tet(), (0.5, 0.5, 0.5), GRIP_RADIUS_M)

    cache: BuiltCache = _LazyBuiltCache(builder)
    assert seen == [], "constructing the cache must not build anything"

    key: CaseKey = ("procedural_skin", "right", "lead", 0.0)
    first = cache[key]
    assert seen == [key], f"one lookup built {len(seen)} cases, expected 1"
    assert cache[key] is first, "a repeat lookup must be served from the cache"
    assert seen == [key], "the cached lookup must not rebuild the case"


def test_frame_spec_defaults_and_validation() -> None:
    """Verify GripHandFrameSpec defaults and right-handed/handedness guards."""
    spec = GripHandFrameSpec(handedness="right")
    assert spec.schema_version == SCHEMA_VERSION == "grip-hand-frame-v1"
    assert spec.origin == "grip_center_at_z0" and spec.units == "m"
    assert spec.axes == ("+x_toe_axis", "+y_minus_face_normal", "+z_to_head")
    assert spec.roll_ownership == "single_application_per_hand"
    assert GripHandFrameSpec(handedness="left").handedness == "left"
    with pytest.raises(ValueError, match="handedness"):
        GripHandFrameSpec(handedness="ambidextrous")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="right-handed"):
        GripHandFrameSpec(axes=("-x_toe_axis", "+y_minus_face_normal", "+z_to_head"))
    with pytest.raises(ValueError, match="schema_version"):
        GripHandFrameSpec(schema_version="grip-hand-frame-v0")


def test_frame_axes_is_a_closed_constant_not_a_handedness_declaration() -> None:
    """Right-handed alone must not satisfy ``axes``; only CANONICAL_AXES does.

    The determinant rejects a left-handed triple; this pins the other half, so
    the frame cannot silently loosen to any right-handed basis (#16033 review).
    """
    right_handed_other_basis = ("+y_minus_face_normal", "+z_to_head", "+x_toe_axis")
    with pytest.raises(ValueError, match="axes must be"):
        GripHandFrameSpec(axes=right_handed_other_basis)


def test_frame_axes_must_be_a_three_tuple_of_labels() -> None:
    """The arity precondition must reject, not the canonical-equality below it.

    A list of the three canonical labels still trips ``axes != CANONICAL_AXES``
    with a different message once the guard is deleted, so only the guard's own
    wording proves it ran; the canonical tuple is the accepted edge.
    """
    for bad_axes in (
        list(CANONICAL_AXES),
        CANONICAL_AXES[:2],
        (*CANONICAL_AXES, "+x_toe_axis"),
    ):
        with pytest.raises(ValueError, match="axes must be a 3-tuple"):
            GripHandFrameSpec(axes=bad_axes)  # type: ignore[arg-type]
    assert GripHandFrameSpec(axes=CANONICAL_AXES).axes == CANONICAL_AXES


def test_axis_label_syntax_is_checked_before_any_geometry() -> None:
    """A label that is not ``<sign><axis>_<meaning>`` must fail as a bad label.

    Without the format guard these inputs surface as an ``IndexError``, a
    ``TypeError`` or the right-handedness message, so the suite stayed green
    while the contract stopped rejecting malformed labels (#16033 replay).
    """
    for bad_label in ("x_toe_axis", "+q_toe_axis", "+", 1):
        malformed = (bad_label, "+y_minus_face_normal", "+z_to_head")
        with pytest.raises(ValueError, match="invalid axis label"):
            GripHandFrameSpec(axes=malformed)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field_name", "wrong_value"),
    [
        ("schema_version", "grip-hand-frame-v2"),
        ("origin", "clubface_centre"),
        ("units", "cm"),
        ("roll_ownership", "shared_application"),
    ],
)
def test_every_declared_frame_field_is_pinned_not_only_axes(
    field_name: str, wrong_value: str
) -> None:
    """Each entry of the validation table must reject a competing value.

    ``roll_ownership`` is the clause ``grip-hand-frame-v1`` is named for, yet
    every existing case passed a correct value, so dropping any one of the four
    from the table left the suite green. The documented default is the accepted
    edge for each field (#16033 replay).
    """
    override: dict[str, str] = {field_name: wrong_value}
    with pytest.raises(ValueError, match=field_name):
        GripHandFrameSpec(handedness="right", **override)
    default = GripHandFrameSpec(handedness="right")
    assert getattr(default, field_name) != wrong_value


# --- The declared axes must describe the frame the shipping code builds ------

#: Repo root; this file sits four directories below it.
REPO_ROOT = Path(__file__).resolve().parents[4]


@lru_cache(maxsize=4)
def _club_fixture(key: str) -> ca.ClubAssembly:
    """Load a real club assembly; the contract is about production geometry."""
    name = f"full_body_spec_anthro_{key}.json"
    path = REPO_ROOT / "docs" / "development" / "full_body_models" / name
    club = ca.assembly_from_spec(json.loads(path.read_text(encoding="utf-8")))
    assert club is not None, f"{key} did not build a club assembly"
    return club


def _club_butt_m(club: ca.ClubAssembly) -> np.ndarray:
    """Grip butt point in the club-body frame, as ``grip_hands`` places it."""
    return np.array([0.0, -club.length_m, club.axis_offset_m])


def _direction_promised_by(label: str, club: ca.ClubAssembly) -> np.ndarray:
    """Club-frame direction ``label`` promises: its sign times its named meaning.

    Every vector is measured through production APIs, never copied from
    ``CANONICAL_AXES``. A malformed or unknown suffix fails, so a relabelled
    axis cannot pass by aliasing its neighbour (#16033 review, finding P2).
    """
    sign_axis, separator, meaning = label.partition("_")
    if not separator or len(sign_axis) != 2 or sign_axis[0] not in "+-":
        raise AssertionError(f"axis label {label!r} is not '<sign><axis>_<meaning>'")
    x_axis, y_axis = gh.face_square_axes(club)
    vectors = {
        "toe_axis": x_axis,
        "minus_face_normal": y_axis,
        "to_head": np.cross(x_axis, y_axis),
    }
    if meaning not in vectors:
        raise AssertionError(f"axis label {label!r} names no production direction")
    return (1.0 if sign_axis[0] == "+" else -1.0) * vectors[meaning]


@pytest.mark.parametrize("key", ("driver", "iron7"))
@pytest.mark.parametrize("hand", list(Hand))
def test_canonical_axes_are_the_columns_grip_hand_frame_returns(key, hand) -> None:
    """The public contract labels the same axes ``grip_hands`` actually builds."""
    club = _club_fixture(key)
    rotation = gh.grip_hand_frame(club, hand)[:3, :3]
    for index, label in enumerate(CANONICAL_AXES):
        assert label[1] == "xyz"[index], f"{label!r} is not column {index}"
        np.testing.assert_allclose(
            rotation[:, index],
            _direction_promised_by(label, club),
            atol=1e-9,
            err_msg=f"{label!r} does not describe column {index} of the frame",
        )


@pytest.mark.parametrize("key", ("driver", "iron7"))
def test_canonical_axis_names_hold_as_club_frame_geometry(key) -> None:
    """Each suffix is a measurable dot fact, not a name matched to itself.

    Pins the three claims the old labels reversed: +x is perpendicular to the
    face normal rather than being it, +y opposes the normal, and +z runs from
    the butt toward the head (#16033 review, finding P2).
    """
    club = _club_fixture(key)
    normal = ca.clubface_vector(club)
    toward_head = ca.clubface_centre(club) - _club_butt_m(club)
    declared = {label: _direction_promised_by(label, club) for label in CANONICAL_AXES}
    assert abs(float(declared["+x_toe_axis"] @ normal)) < 1e-12
    assert float(declared["+y_minus_face_normal"] @ normal) < 0.0
    assert float(declared["+z_to_head"] @ toward_head) > 0.0


def test_declared_z_axis_is_the_axis_the_roll_transform_turns_about() -> None:
    """``roll_ownership`` turns about local +z, so that label fixes the roll sign.

    A contract naming +z toward the butt would invert every consumer's roll.
    Both the wrong axis and the wrong sign are asserted to fail, so this cannot
    pass on a symmetric accident (#16033 review, finding P2).
    """
    club = _club_fixture("driver")
    zero = gh.grip_hand_frame(club, Hand.LEAD)[:3, :3]
    pose = replace(
        DEFAULT_GRIP_POSE,
        lead_shaft_roll_deg=SHAFT_ROLL_DEG,
        trail_shaft_roll_deg=SHAFT_ROLL_DEG,
    )
    rolled = gh.grip_hand_frame(club, Hand.LEAD, pose)[:3, :3]
    toward_head = ca.clubface_centre(club) - _club_butt_m(club)

    def turn(axis: np.ndarray, deg: float) -> np.ndarray:
        return zero @ apply_shaft_roll(np.eye(3), axis, deg)[:3, :3]

    np.testing.assert_allclose(
        rolled, turn(APPEARANCE_GRIP_SHAFT_AXIS, SHAFT_ROLL_DEG), atol=1e-12
    )
    reversed_axis = turn(-APPEARANCE_GRIP_SHAFT_AXIS, SHAFT_ROLL_DEG)
    reversed_sign = turn(APPEARANCE_GRIP_SHAFT_AXIS, -SHAFT_ROLL_DEG)
    assert not np.allclose(rolled, reversed_axis, atol=1e-6)
    assert not np.allclose(rolled, reversed_sign, atol=1e-6)

    z_label = CANONICAL_AXES[2]
    assert z_label[1] == "z", f"third canonical axis must be the z column: {z_label!r}"
    declared_z = _direction_promised_by(z_label, club)
    np.testing.assert_allclose(declared_z, zero[:, 2], atol=1e-12)
    assert float(declared_z @ toward_head) > 0.0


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


def test_immutable_rest_buffers_reject_a_writeable_input() -> None:
    """Direct construction must fail closed, not alias a caller-editable buffer.

    ``freeze_rest_buffers`` is the sanctioned path, but the dataclass guard is what
    stops a caller from building ``ImmutableRestBuffers`` straight off a live array
    and treating it as rest state. Both halves are needed: read-only input builds.
    """
    tet = _tet()
    ov, of = tet.vertices.copy(), tet.faces.copy()
    assert ov.flags.writeable and of.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        ImmutableRestBuffers(vertices=ov, faces=of)
    frozen = freeze_rest_buffers(ov, of)
    rebuilt = ImmutableRestBuffers(vertices=frozen.vertices, faces=frozen.faces)
    _assert_readonly(rebuilt)


def test_face_index_limit_is_the_last_vertex_index() -> None:
    """``vertex_count`` itself must be rejected; ``vertex_count - 1`` must not be.

    The existing out-of-range case uses index 999 against a 4-vertex mesh, which
    passes for both ``>= vertex_count`` and ``> vertex_count``, so the boundary
    where an off-by-one starts indexing one past the array was unpinned.
    """
    tet = _tet()
    vertex_count = int(tet.vertices.shape[0])
    last_valid = np.array([[0, 1, vertex_count - 1]], dtype=np.int64)
    assert not freeze_rest_buffers(tet.vertices, last_valid).faces.flags.writeable
    with pytest.raises(ValueError, match="face indices"):
        freeze_rest_buffers(tet.vertices, np.array([[0, 1, vertex_count]], np.int64))


def test_vertex_dtype_guard_rejects_bool_and_object_payloads() -> None:
    """Bool and text vertices must fail as a type error, not be coerced.

    ``np.array(..., dtype=np.float64)`` converts ``True`` to ``1.0`` without
    complaint, so deleting the dtype guard would let a selection mask be posed
    as metre-scale geometry. The existing bad-input sweep only passes floats and
    NaNs, which the later finiteness check already rejects. Integer vertices are
    the accepted edge because they stay numeric.
    """
    faces = np.array([[0, 0, 0]], dtype=np.int64)
    for bad_vertices in (
        np.array([[True, False, True]]),
        np.array([["a", "b", "c"]], dtype=object),
    ):
        with pytest.raises(ValueError, match="vertices must have numeric dtype"):
            freeze_rest_buffers(bad_vertices, faces)
    integer = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.int64)
    assert not freeze_rest_buffers(integer, faces).vertices.flags.writeable


def test_vertex_shape_guard_owns_the_three_column_bound() -> None:
    """``(V, 2)`` and 1-D inputs must fail the vertex bound, not a later step.

    With the guard deleted a 2x2 array survives coercion and either trips the
    face-index bound or builds cleanly, which is why the existing empty-mesh
    case kept the suite green through that deletion. One row is the accepted
    edge, so the bound cannot simply be removed as "too strict".
    """
    for bad_vertices in (np.zeros((2, 2)), np.zeros(3)):
        with pytest.raises(ValueError, match=r"vertices must have shape \(V, 3\)"):
            freeze_rest_buffers(bad_vertices, np.array([[0, 0, 0]], np.int64))
    assert not freeze_rest_buffers(
        np.zeros((1, 3)), np.array([[0, 0, 0]], np.int64)
    ).vertices.flags.writeable


def test_face_shape_guard_rejects_non_triangles_and_an_empty_soup() -> None:
    """Faces must be ``(F, 3)`` with at least one triangle, by that guard's words.

    Deleting it lets a (1, 2) index pair through to construction, and turns the
    empty case into a numpy reduction error rather than a contract violation, so
    neither is distinguishable from a pass by the existing cases.
    """
    verts = _tet().vertices
    for bad_faces in (
        np.array([[0, 1]], dtype=np.int64),
        np.empty((0, 3), dtype=np.int64),
    ):
        with pytest.raises(ValueError, match=r"faces must have shape \(F, 3\)"):
            freeze_rest_buffers(verts, bad_faces)
    assert not freeze_rest_buffers(
        verts, np.array([[0, 1, 2]], np.int64)
    ).faces.flags.writeable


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


def test_validate_mesh_integrity_thresholds_are_validated() -> None:
    """A negative area, a negative face allowance or a NaN dot must not silently run.

    Each threshold turns into a comparison, so a nonsensical value would report a
    mesh valid (or invalid) for the wrong reason. Defaults are re-checked so an
    always-raising implementation cannot pass this test.
    """
    tet = _tet()
    for kwargs in (
        {"min_face_area_m2": -1.0},
        {"max_degenerate_faces": -1},
        {"min_outward_dot": float("nan")},
    ):
        with pytest.raises(
            ValueError, match="thresholds must be finite and non-negative"
        ):
            validate_mesh_integrity(tet.vertices, tet.faces, **kwargs)
    assert validate_mesh_integrity(tet.vertices, tet.faces).is_valid


def test_outward_normal_rule_is_independent_of_the_volume_rule() -> None:
    """A correctly wound mesh can still fail the facing threshold alone.

    Both existing invalid-mesh cases invert the winding, which breaks signed
    volume at the same time, so deleting the ``mean_outward_dot`` check left the
    suite green even though the report advertises outward facing as a property.
    Raising the threshold separates the two rules; the documented default must
    still accept the same mesh.
    """
    tet = _tet()
    baseline = validate_mesh_integrity(tet.vertices, tet.faces)
    assert baseline.is_valid and baseline.signed_volume > 0.0
    strict = validate_mesh_integrity(
        tet.vertices, tet.faces, min_outward_dot=baseline.mean_outward_dot + 1e-4
    )
    assert not strict.is_valid
    assert any("outward normal dot" in v for v in strict.violations)
    assert strict.signed_volume > 0.0, "the mesh stopped being positively wound"
    assert not any("signed volume" in v for v in strict.violations), (
        "the volume rule fired too, so this case does not isolate the facing check"
    )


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


def test_assert_single_application_shaft_roll_rejects_degenerate_parameters() -> None:
    """``atol`` <= 0 or a non-finite angle is a caller error, not a verdict.

    With a zero or negative tolerance the comparison below it can no longer mean
    "one rigid rotation applied once", so the guard must raise ValueError rather
    than report a pass or an AssertionError. The documented default still passes.
    """
    verts, th = _tet().vertices, np.radians(SHAFT_ROLL_DEG)
    rot = np.array(
        [[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]]
    )
    once = verts @ rot.T
    for args, kwargs in (
        ((SHAFT_ROLL_DEG,), {"atol": 0.0}),
        ((SHAFT_ROLL_DEG,), {"atol": -1e-6}),
        ((float("nan"),), {}),
        ((float("inf"),), {}),
    ):
        with pytest.raises(
            ValueError, match="roll_deg must be finite and atol must be positive"
        ):
            assert_single_application_shaft_roll(verts, once, *args, **kwargs)
    assert_single_application_shaft_roll(verts, once, SHAFT_ROLL_DEG)


def _rolled_about_shaft(verts: np.ndarray, roll_deg: float) -> np.ndarray:
    """Rotate ``verts`` once about the appearance shaft axis, as the backends do."""
    rot = apply_shaft_roll(np.eye(3), APPEARANCE_GRIP_SHAFT_AXIS, roll_deg)
    return verts @ rot[:3, :3].T


def test_shape_mismatch_is_reported_by_the_roll_guard_itself() -> None:
    """The guard must name the mismatch; a numpy broadcast error is not a verdict.

    ``test_roll_ownership_rejects_an_unposed_rest_mesh`` matches the substring
    "shape", which numpy's own broadcast message also carries, so the guard
    could be deleted and that case would still pass on the library's error.
    Matching the guard's wording pins it, and equal shapes must still pass.
    """
    verts = _tet().vertices
    with pytest.raises(ValueError, match="vertex shape mismatch"):
        assert_single_application_shaft_roll(verts[:-1], verts, SHAFT_ROLL_DEG)
    assert_single_application_shaft_roll(verts, verts, 0.0, atol=ROLL_ATOL_M)


def test_single_application_tolerance_is_pinned_to_a_metre_value() -> None:
    """1e-6 m is load-bearing, so the number itself must be pinned.

    Every roll assertion reaches the constant through ``ROLL_ATOL_M``, which
    means loosening it moves the tests along with it and nothing fails: the
    alias test alone cannot protect the bound. A 0.1 deg stray rotation displaces
    this tetrahedron by ~1.0e-4 m, so it must fail at the pinned bound and
    succeed at the 1e-2 bound it would silently become.
    """
    assert SINGLE_APPLICATION_ATOL_M == 1e-6
    verts = _tet().vertices
    once = _rolled_about_shaft(verts, SHAFT_ROLL_DEG)
    stray = _rolled_about_shaft(once, 0.1)
    with pytest.raises(AssertionError, match="shaft roll mismatch"):
        assert_single_application_shaft_roll(once, stray, 0.0)
    assert_single_application_shaft_roll(once, stray, 0.0, atol=1e-2)


def test_declared_handedness_decides_the_roll_ownership_verdict() -> None:
    """A contract spec that contradicts the pose must fail, not be echoed back.

    ``GripHandFrameSpec.handedness`` is consumed here: the same shipped geometry
    passes for the hand that posed it and fails for the other one, so the field
    can change a verdict (#16033 review, finding 1).
    """
    rest = _tet().vertices
    for posed in HANDEDNESS:
        other: Handedness = "left" if posed == "right" else "right"
        grip = _with_roll(GripSpec.legacy(handedness=posed), "lead", SHAFT_ROLL_DEG)
        rolled = _rolled_about_shaft(rest, resolved_shaft_roll_deg(grip, "lead"))
        verify_roll_ownership(
            GripHandFrameSpec(handedness=posed), grip, "lead", rest, rolled
        )
        with pytest.raises(ValueError, match="handedness"):
            verify_roll_ownership(
                GripHandFrameSpec(handedness=other), grip, "lead", rest, rolled
            )


def test_roll_ownership_binds_the_declaration_to_the_geometry() -> None:
    """Matching declaration, wrong geometry: sign and double-roll must fail."""
    rest = _tet().vertices
    grip = _with_roll(GripSpec.legacy(handedness="right"), "trail", SHAFT_ROLL_DEG)
    spec = GripHandFrameSpec(handedness="right")
    mirrored = _rolled_about_shaft(rest, -resolved_shaft_roll_deg(grip, "trail"))
    with pytest.raises(AssertionError):
        verify_roll_ownership(spec, grip, "trail", rest, mirrored)
    doubled = _rolled_about_shaft(
        _rolled_about_shaft(rest, SHAFT_ROLL_DEG), SHAFT_ROLL_DEG
    )
    with pytest.raises(AssertionError, match="double-applied"):
        verify_roll_ownership(spec, grip, "trail", rest, doubled)


def test_roll_ownership_rejects_an_unposed_rest_mesh() -> None:
    """Zero roll is a valid single application; a mismatched shape is not."""
    rest = _tet().vertices
    grip = _with_roll(GripSpec.legacy(handedness="right"), "lead", 0.0)
    spec = GripHandFrameSpec(handedness="right")
    verify_roll_ownership(spec, grip, "lead", rest, rest.copy())
    with pytest.raises(ValueError, match="shape"):
        verify_roll_ownership(spec, grip, "lead", rest, rest[:-1])


def test_roll_ownership_rejects_a_side_outside_the_hand_contract() -> None:
    """An unknown ``side`` must be refused as a bad argument, not read as trail.

    ``resolved_shaft_roll_deg`` treats any role that is not ``"lead"`` as the
    trail hand, so without the guard an unsupported side would be silently
    resolved to the other hand's roll and reported as a geometry mismatch. The
    lead is pinned to a roll the trail deliberately does not carry, so the
    mutant fails with the wrong error rather than passing.
    """
    rest = _tet().vertices
    grip = _with_roll(
        _with_roll(GripSpec.legacy(handedness="right"), "lead", SHAFT_ROLL_DEG),
        "trail",
        0.0,
    )
    spec = GripHandFrameSpec(handedness="right")
    rolled = _rolled_about_shaft(rest, resolved_shaft_roll_deg(grip, "lead"))
    verify_roll_ownership(spec, grip, "lead", rest, rolled)
    with pytest.raises(ValueError, match="side must be one of"):
        verify_roll_ownership(
            spec,
            grip,
            "center",
            rest,
            rolled,  # type: ignore[arg-type]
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


def test_blank_backend_name_is_refused_before_the_backend_is_compared() -> None:
    """An empty backend name is a caller error even when the result agrees.

    Every existing case passes two *different* names, so with the guard removed
    an empty name still matches an empty ``result.backend`` and the contract
    builds happily — the check was untested, not merely unreachable.
    """
    tet = _tet()
    for blank in ("", "   "):
        unnamed = HandVisualResult(blank, "lead", tet, (0.5, 0.5, 0.5), GRIP_RADIUS_M)
        with pytest.raises(ValueError, match="non-empty string"):
            build_backend_frame_contract(blank, unnamed)
    named = HandVisualResult("b", "lead", tet, (0.5, 0.5, 0.5), GRIP_RADIUS_M)
    assert build_backend_frame_contract("b", named).schema_version == SCHEMA_VERSION


def test_contract_rejects_a_result_that_carries_no_mesh() -> None:
    """``HandVisualResult`` validates ``side`` but not ``mesh``, so the seam must.

    A backend that returns a result without geometry would otherwise reach the
    integrity validator as an ``AttributeError``, which the suite would read as
    an unrelated crash rather than a contract violation.
    """
    meshless = HandVisualResult(
        "b",
        "lead",
        None,
        (0.5, 0.5, 0.5),
        GRIP_RADIUS_M,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="result.mesh must be Mesh"):
        build_backend_frame_contract("b", meshless)
    with_mesh = HandVisualResult("b", "lead", _tet(), (0.5, 0.5, 0.5), GRIP_RADIUS_M)
    declared = build_backend_frame_contract("b", with_mesh)
    assert declared.schema_version == SCHEMA_VERSION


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


def test_procedural_skin_verifies_roll_ownership_on_shipping_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shipping seam consumes the spec it was handed, not just builds it."""
    import src.shared.python.model_appearance.hand_backends.procedural_skin as ps

    seen: list[tuple[Handedness, HandSide]] = []
    real = ps.verify_roll_ownership

    def spy(
        spec: GripHandFrameSpec,
        grip_spec: GripSpec,
        side: HandSide,
        *args: object,
        **kwargs: object,
    ) -> None:
        seen.append((spec.handedness, side))
        real(spec, grip_spec, side, *args, **kwargs)

    monkeypatch.setattr(ps, "verify_roll_ownership", spy)
    grip = _with_roll(GripSpec.legacy(handedness="left"), "trail", SHAFT_ROLL_DEG)
    res = build_hand_visual(
        grip, "trail", grip_radius_m=GRIP_RADIUS_M, backend="procedural_skin"
    )
    assert seen == [("left", "trail")]
    assert res.side == "trail"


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
