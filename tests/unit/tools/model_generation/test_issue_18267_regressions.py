"""Regression tests for UpstreamDrift#18267 (cases 1-8 plus mirroring).

Contracts enforced here:

1. ``ManualBuilder.add_segment`` treats prismatic joint limits as metres
   (stored unchanged) and angular joint limits as degrees (converted to
   radians).
2. ``add_segment`` is atomic: when the joint half is rejected, the link
   half is rolled back so a corrected retry cannot hit a duplicate name.
3. ``URDFTextEditor.validate`` reports an ERROR for non-finite mass values
   (NaN/inf) and for a joint ``parent``/``child`` element that lacks its
   ``link`` attribute.
4. ``DiffResult.unified_diff`` is a standard unified diff: the ``---``,
   ``+++`` and ``@@`` header lines each end with a newline.
5. ``get_side_by_side_diff(context_lines=N)`` returns only the changed rows
   plus up to N unchanged rows adjacent to each change; N must be a
   non-negative int (bool is rejected).
6. ``set_content`` validates its arguments before mutating anything, so a
   rejected call leaves content and history unchanged.
7. ``URDFTextEditor`` requires ``max_history`` to be an int >= 1 (bool
   rejected) at construction time.
8. ``ParsedModel.get_subtree`` returns [] for an unknown link, and
   ``FrankensteinEditor.copy_subtree`` returns False for an unknown root
   link without disturbing the existing clipboard.
9. Mirroring is a right-handed reflection ``M`` (``-1`` on the mirror axis):
   positions and prismatic axes transform as ``M v``, revolute/continuous
   axes as axial vectors ``-M a``, orientations as ``M R M^-1`` (so a yaw of
   +pi/2 mirrored about x becomes -pi/2), and inertia as ``M I M``.
   Mirroring twice restores the original.
"""

from __future__ import annotations

import math

import pytest

from src.shared.python.model_generation.builders.manual_builder import ManualBuilder
from src.shared.python.model_generation.converters.urdf_parser import ParsedModel
from src.shared.python.model_generation.core.types import (
    Inertia,
    Joint,
    JointType,
    Link,
    Origin,
)
from src.shared.python.model_generation.editor.frankenstein_editor import (
    FrankensteinEditor,
)
from src.shared.python.model_generation.editor.text_editor import (
    URDFTextEditor,
    ValidationSeverity,
)

pytestmark = pytest.mark.unit

SIMPLE_URDF = (
    '<robot name="r">'
    '<link name="base_link"/>'
    '<link name="arm_link"/>'
    '<joint name="base_to_arm" type="fixed">'
    '<parent link="base_link"/><child link="arm_link"/>'
    "</joint>"
    "</robot>"
)


def _builder_with_base() -> ManualBuilder:
    builder = ManualBuilder("robot")
    builder.add_link(
        Link(name="base", inertia=Inertia(ixx=1.0, iyy=1.0, izz=1.0, mass=1.0))
    )
    return builder


class TestPrismaticLimitsStayInMetres:
    """Case 1: prismatic limits must not be degree-converted."""

    def test_prismatic_limits_unchanged(self) -> None:
        builder = _builder_with_base()
        builder.add_segment(
            {
                "name": "slide",
                "parent": "base",
                "joint": {
                    "type": "prismatic",
                    "limits": {"lower": -0.1, "upper": 0.2},
                },
            }
        )
        limits = builder.joints[0].limits
        assert limits is not None
        assert limits.lower == pytest.approx(-0.1)
        assert limits.upper == pytest.approx(0.2)

    def test_revolute_limits_still_converted_from_degrees(self) -> None:
        builder = _builder_with_base()
        builder.add_segment(
            {
                "name": "hinge",
                "parent": "base",
                "joint": {
                    "type": "revolute",
                    "limits": {"lower": -90.0, "upper": 45.0},
                },
            }
        )
        limits = builder.joints[0].limits
        assert limits is not None
        assert limits.lower == pytest.approx(-math.pi / 2)
        assert limits.upper == pytest.approx(math.pi / 4)


class TestAddSegmentAtomicity:
    """Case 2: a rejected joint must not leave the new link behind."""

    def test_rejected_joint_rolls_back_link(self) -> None:
        builder = _builder_with_base()
        with pytest.raises(ValueError, match="missing"):
            builder.add_segment({"name": "orphan", "parent": "missing"})
        assert "orphan" not in builder.get_link_names()

    def test_corrected_retry_succeeds(self) -> None:
        builder = _builder_with_base()
        with pytest.raises(ValueError, match="missing"):
            builder.add_segment({"name": "orphan", "parent": "missing"})
        builder.add_segment({"name": "orphan", "parent": "base"})
        assert "orphan" in builder.get_link_names()


class TestValidationNonfiniteAndMissingRefs:
    """Case 3: non-finite mass and link-less parent/child are errors."""

    @pytest.mark.parametrize("value", ["NaN", "inf", "-inf"])
    def test_nonfinite_mass_is_error(self, value: str) -> None:
        editor = URDFTextEditor()
        editor.load_string(
            '<robot name="r"><link name="a"><inertial>'
            f'<mass value="{value}"/>'
            "</inertial></link></robot>"
        )
        messages = editor.validate()
        assert any(
            m.severity == ValidationSeverity.ERROR and "mass" in m.message.lower()
            for m in messages
        )

    @pytest.mark.parametrize("role", ["parent", "child"])
    def test_joint_ref_without_link_attribute_is_error(self, role: str) -> None:
        other = "child" if role == "parent" else "parent"
        editor = URDFTextEditor()
        editor.load_string(
            '<robot name="r"><link name="a"/><link name="b"/>'
            '<joint name="j" type="fixed">'
            f'<{role}/><{other} link="b"/></joint></robot>'
        )
        messages = editor.validate()
        assert any(
            m.severity == ValidationSeverity.ERROR and role in m.message.lower()
            for m in messages
        )


class TestUnifiedDiffHeaders:
    """Case 4: unified diff headers must not collapse onto one line."""

    def test_headers_are_newline_separated(self) -> None:
        editor = URDFTextEditor()
        editor.load_string("line1\n")
        diff = editor.get_diff_with_string("line2\n")
        assert diff.unified_diff.startswith("--- original\n+++ modified\n")
        assert "@@ -1 +1 @@\n" in diff.unified_diff

    def test_trailing_newline_removed_is_visible_in_diff(self) -> None:
        editor = URDFTextEditor()
        editor.load_string("<a/>\n")
        diff = editor.get_diff_with_string("<a/>")
        assert diff.has_changes
        assert diff.unified_diff != ""
        assert "\\ No newline at end of file\n" in diff.unified_diff
        assert len(diff.hunks) == 1
        assert diff.additions == 1
        assert diff.deletions == 1

    def test_trailing_newline_added_is_visible_in_diff(self) -> None:
        editor = URDFTextEditor()
        editor.load_string("<a/>")
        diff = editor.get_diff_with_string("<a/>\n")
        assert diff.has_changes
        assert diff.unified_diff != ""
        assert "\\ No newline at end of file\n" in diff.unified_diff
        assert len(diff.hunks) == 1
        assert diff.additions == 1
        assert diff.deletions == 1

    def test_identical_content_without_trailing_newline_has_no_diff(self) -> None:
        editor = URDFTextEditor()
        editor.load_string("<a/>")
        diff = editor.get_diff_with_string("<a/>")
        assert not diff.has_changes
        assert diff.unified_diff == ""
        assert diff.hunks == []


class TestSideBySideContextLines:
    """Case 5: context_lines must trim unchanged rows around changes."""

    def _rows(self, context_lines: int) -> list[tuple[str | None, str | None, str]]:
        original = "\n".join(f"line{i}" for i in range(20))
        modified = original.replace("line10", "CHANGED")
        editor = URDFTextEditor()
        editor.load_string(original)
        return editor.get_side_by_side_diff(
            original, modified, context_lines=context_lines
        )

    def test_zero_context_returns_only_changes(self) -> None:
        rows = self._rows(0)
        assert rows == [("line10", "CHANGED", "replace")]

    def test_context_limits_equal_rows(self) -> None:
        assert len(self._rows(3)) == 7  # 1 change + 3 before + 3 after
        assert len(self._rows(10)) == 20

    @pytest.mark.parametrize("bad", [-1, True])
    def test_invalid_context_lines_rejected(self, bad: object) -> None:
        editor = URDFTextEditor()
        editor.load_string("a")
        with pytest.raises(ValueError):
            editor.get_side_by_side_diff("a", "b", context_lines=bad)  # type: ignore[arg-type]


class TestSetContentAtomicity:
    """Case 6: a rejected set_content must not change content or history."""

    def test_none_description_leaves_state_unchanged(self) -> None:
        editor = URDFTextEditor()
        editor.load_string("old")
        history_before = editor.get_history()
        with pytest.raises(ValueError):
            editor.set_content("new", description=None)  # type: ignore[arg-type]
        assert editor.get_content() == "old"
        assert editor.get_history() == history_before


class TestMaxHistoryValidation:
    """Case 7: max_history must be a positive int (bool rejected)."""

    @pytest.mark.parametrize("bad", [-1, 0, True])
    def test_invalid_max_history_rejected_at_construction(self, bad: object) -> None:
        with pytest.raises(ValueError):
            URDFTextEditor(max_history=bad)  # type: ignore[arg-type]

    def test_positive_max_history_loads(self) -> None:
        editor = URDFTextEditor(max_history=1)
        editor.load_string("x")
        assert editor.get_content() == "x"


class TestMissingSubtreeClipboard:
    """Case 8: a missing subtree root must not replace the clipboard."""

    def test_get_subtree_unknown_link_returns_empty(self) -> None:
        model = ParsedModel(
            name="r",
            links=[Link(name="a", inertia=Inertia(ixx=1.0, iyy=1.0, izz=1.0))],
        )
        assert model.get_subtree("missing") == []

    def test_copy_missing_subtree_preserves_clipboard(self) -> None:
        editor = FrankensteinEditor()
        editor.load_model("m", SIMPLE_URDF)
        assert editor.copy_subtree("m", "arm_link") is True
        before = editor.get_clipboard_info()
        assert editor.copy_subtree("m", "missing") is False
        assert editor.get_clipboard_info() == before


def _revolute_builder() -> ManualBuilder:
    builder = ManualBuilder("robot", validate_on_add=False)
    builder.add_link(
        Link(name="base", inertia=Inertia(ixx=1.0, iyy=1.0, izz=1.0, mass=1.0))
    )
    builder.add_link(
        Link(name="arm", inertia=Inertia(ixx=1.0, iyy=1.0, izz=1.0, mass=1.0))
    )
    builder.add_joint(
        Joint(
            name="j",
            joint_type=JointType.REVOLUTE,
            parent="base",
            child="arm",
            origin=Origin(xyz=(1.0, 2.0, 3.0), rpy=(0.0, 0.0, math.pi / 2)),
            axis=(1.0, 0.0, 0.0),
        )
    )
    return builder


class TestMirrorReflectionConvention:
    """Mirroring is a right-handed reflection (see module docstring)."""

    def test_yaw_flips_sign_under_x_mirror(self) -> None:
        mirrored = _revolute_builder().get_mirrored("x")
        assert mirrored.joints[0].origin.rpy[2] == pytest.approx(-math.pi / 2)
        assert mirrored.joints[0].origin.xyz == (-1.0, 2.0, 3.0)

    def test_revolute_axis_is_axial(self) -> None:
        # Axial vector: -M a. Mirror about x of axis (1,0,0) stays (1,0,0);
        # mirror about y flips it to (-1,0,0).
        assert _revolute_builder().get_mirrored("x").joints[0].axis == (1.0, 0.0, 0.0)
        assert _revolute_builder().get_mirrored("y").joints[0].axis == (-1.0, 0.0, 0.0)

    def test_prismatic_axis_is_polar(self) -> None:
        builder = ManualBuilder("robot", validate_on_add=False)
        builder.add_link(
            Link(name="base", inertia=Inertia(ixx=1.0, iyy=1.0, izz=1.0, mass=1.0))
        )
        builder.add_link(
            Link(name="slide", inertia=Inertia(ixx=1.0, iyy=1.0, izz=1.0, mass=1.0))
        )
        builder.add_joint(
            Joint(
                name="j",
                joint_type=JointType.PRISMATIC,
                parent="base",
                child="slide",
                axis=(1.0, 0.0, 0.0),
            )
        )
        assert builder.get_mirrored("x").joints[0].axis == (-1.0, 0.0, 0.0)

    def test_double_mirror_restores_orientation_and_axis(self) -> None:
        builder = _revolute_builder()
        builder.mirror("x")
        builder.mirror("x")
        assert builder.joints[0].origin.rpy[2] == pytest.approx(math.pi / 2)
        assert builder.joints[0].axis == (1.0, 0.0, 0.0)


MIRROR_INERTIA_URDF = """<robot name="r">
<link name="base_link"/>
<link name="left_arm"><inertial><origin xyz="0.05 0.30 -0.02"/><mass value="2"/>
<inertia ixx="1" iyy="2" izz="3" ixy="0.1" ixz="0.2" iyz="0.3"/></inertial></link>
<joint name="left_shoulder" type="revolute"><parent link="base_link"/><child link="left_arm"/>
<origin xyz="0 0.2 0"/><axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>"""


class TestMirrorSubtreeInertia:
    """mirror_subtree must reflect COM and products of inertia (M I M)."""

    @pytest.mark.parametrize(
        ("axis", "expected_com", "expected_products"),
        [
            ("y", (0.05, -0.30, -0.02), (-0.1, 0.2, -0.3)),
            ("x", (-0.05, 0.30, -0.02), (-0.1, -0.2, 0.3)),
            ("z", (0.05, 0.30, 0.02), (0.1, -0.2, -0.3)),
        ],
    )
    def test_mirror_subtree_reflects_inertia(
        self,
        axis: str,
        expected_com: tuple[float, float, float],
        expected_products: tuple[float, float, float],
    ) -> None:
        editor = FrankensteinEditor()
        editor.load_model("m", MIRROR_INERTIA_URDF)
        new_name = editor.mirror_subtree("m", "left_arm", axis)[0]
        inertia = editor.get_model("m").get_link(new_name).inertia
        assert inertia.center_of_mass == pytest.approx(expected_com)
        assert (inertia.ixy, inertia.ixz, inertia.iyz) == pytest.approx(
            expected_products
        )
        assert (inertia.ixx, inertia.iyy, inertia.izz) == pytest.approx((1.0, 2.0, 3.0))
        assert inertia.mass == pytest.approx(2.0)


class TestPartialPrismaticLimits:
    """Partial limits must not be stored inverted; bad values rejected."""

    @pytest.mark.parametrize(
        "limits",
        [
            {"lower": 0.2},
            {"upper": -0.2},
            {"lower": 0.2, "upper": 0.1},
            {"lower": float("nan"), "upper": 0.1},
            {"lower": -0.1, "upper": float("inf")},
            {"lower": True, "upper": 0.1},
            {"lower": "0", "upper": 0.1},
        ],
    )
    def test_inverted_or_invalid_prismatic_limits_rejected(
        self, limits: dict[str, object]
    ) -> None:
        builder = _builder_with_base()
        with pytest.raises(ValueError, match="limits"):
            builder.add_segment(
                {
                    "name": "slide",
                    "parent": "base",
                    "joint": {"type": "prismatic", "limits": limits},
                }
            )
        assert "slide" not in builder.get_link_names()
