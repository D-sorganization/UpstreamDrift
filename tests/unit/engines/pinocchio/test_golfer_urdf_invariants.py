"""URDF-level invariants for the Pinocchio golfer model (issue #4112).

These checks parse ``golfer.urdf`` and ``golfer_ik.urdf`` as plain XML and
do not require the pinocchio runtime. They guard the cross-engine
parity-spec §2.6 contract that the club is welded to a virtual
``mid_hands`` frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import defusedxml.ElementTree as ElementTree  # type: ignore[import-untyped]
import pytest

if TYPE_CHECKING:  # annotations only; XML is parsed by defusedxml
    import xml.etree.ElementTree as ET  # nosec B405 # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - type annotations only

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).parents[4]
GOLFER_URDF = (
    REPO_ROOT / "src/engines/physics_engines/pinocchio/models/generated/golfer.urdf"
)
GOLFER_IK_URDF = (
    REPO_ROOT / "src/engines/physics_engines/pinocchio/models/generated/golfer_ik.urdf"
)


@pytest.fixture(scope="module")
def golfer_root() -> ET.Element:
    if not GOLFER_URDF.exists():
        pytest.skip(f"{GOLFER_URDF} not found")
    return ElementTree.parse(GOLFER_URDF).getroot()


@pytest.fixture(scope="module")
def golfer_ik_root() -> ET.Element:
    if not GOLFER_IK_URDF.exists():
        pytest.skip(f"{GOLFER_IK_URDF} not found")
    return ElementTree.parse(GOLFER_IK_URDF).getroot()


def _link_names(root: ET.Element) -> set[str]:
    return {el.attrib["name"] for el in root.findall("link")}


def _joint_by_name(root: ET.Element, name: str) -> ET.Element | None:
    for j in root.findall("joint"):
        if j.attrib.get("name") == name:
            return j
    return None


class TestMidHandsLinkPresent:
    def test_mid_hands_link_exists(self, golfer_root) -> None:
        assert "mid_hands" in _link_names(golfer_root), (
            "`mid_hands` virtual link missing from golfer.urdf"
        )

    def test_mid_hands_parent_is_thorax3(self, golfer_root) -> None:
        joint = _joint_by_name(golfer_root, "thorax3_to_mid_hands")
        assert joint is not None, "thorax3_to_mid_hands joint missing"
        assert joint.attrib["type"] == "fixed"
        assert joint.find("parent").attrib["link"] == "thorax3"
        assert joint.find("child").attrib["link"] == "mid_hands"

    def test_mid_hands_origin_at_grip_centre(self, golfer_root) -> None:
        """The mid_hands link sits on the body midline below thorax3, at the
        midpoint of the two hand-tip frames in the address pose."""
        joint = _joint_by_name(golfer_root, "thorax3_to_mid_hands")
        origin = joint.find("origin").attrib["xyz"].split()
        x, y, z = (float(v) for v in origin)
        # x and y must be on the sagittal/midsagittal plane (== 0)
        assert abs(x) <= 1e-9
        assert abs(y) <= 1e-9
        # z places mid_hands at the height of the hand tips relative to
        # thorax3 (~ -0.17 m) — see header comment for derivation.
        assert -0.20 <= z <= -0.14


class TestClubWeldedToMidHands:
    def test_mid_hands_to_club_shaft_joint(self, golfer_root) -> None:
        joint = _joint_by_name(golfer_root, "mid_hands_to_club_shaft")
        assert joint is not None, (
            "Club must be welded to mid_hands; mid_hands_to_club_shaft missing"
        )
        assert joint.attrib["type"] == "fixed"
        assert joint.find("parent").attrib["link"] == "mid_hands"
        assert joint.find("child").attrib["link"] == "club_shaft"

    def test_old_hand_left_to_club_joint_removed(self, golfer_root) -> None:
        assert _joint_by_name(golfer_root, "hand_left_to_club_shaft") is None, (
            "Stale hand_left_to_club_shaft joint should be replaced by "
            "mid_hands_to_club_shaft"
        )


class TestPelvisIsRoot:
    """Pelvis must remain the URDF root link so callers can attach the
    free-flyer joint at load time via ``pin.JointModelFreeFlyer()``."""

    def test_pelvis_has_no_parent(self, golfer_root) -> None:
        children = {
            j.find("child").attrib["link"] for j in golfer_root.findall("joint")
        }
        assert "pelvis" not in children, "pelvis must be the root link of golfer.urdf"

    def test_pelvis_root_in_ik(self, golfer_ik_root) -> None:
        children = {
            j.find("child").attrib["link"] for j in golfer_ik_root.findall("joint")
        }
        assert "pelvis" not in children


class TestHeaderDocumentation:
    """Acceptance criterion 4: header comment block declares scope."""

    def test_golfer_urdf_has_scope_header(self) -> None:
        text = GOLFER_URDF.read_text(encoding="utf-8")
        assert "forward-simulation" in text.lower()
        assert "mid_hands" in text
        assert "floating base" in text.lower() or "free-flyer" in text.lower()

    def test_golfer_ik_urdf_has_scope_header(self) -> None:
        text = GOLFER_IK_URDF.read_text(encoding="utf-8")
        assert "ik" in text.lower()
        assert "no club" in text.lower() or "club is tracked externally" in text.lower()


def _inertia_tensor(link: ET.Element) -> tuple[float, ...]:
    inertia = link.find("inertial/inertia")
    assert inertia is not None, f"link {link.attrib.get('name')} has no inertia"
    return tuple(
        float(inertia.attrib[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
    )


def _principal_moments(values: tuple[float, ...]) -> tuple[float, ...]:
    np = pytest.importorskip("numpy")
    ixx, iyy, izz, ixy, ixz, iyz = values
    tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    assert np.allclose(tensor, tensor.T), "inertia tensor must be symmetric"
    return tuple(sorted(float(v) for v in np.linalg.eigvalsh(tensor)))


class TestInertiaTensorGate:
    """Every link tensor must be physically realizable (#16540)."""

    @pytest.mark.parametrize("urdf_path", [GOLFER_URDF, GOLFER_IK_URDF])
    def test_principal_moments_positive(self, urdf_path: Path) -> None:
        root = ElementTree.parse(urdf_path).getroot()
        for link in root.findall("link"):
            if link.find("inertial") is None:
                continue
            for moment in _principal_moments(_inertia_tensor(link)):
                assert moment > 0, f"{link.attrib['name']} non-positive moment"

    @pytest.mark.parametrize("urdf_path", [GOLFER_URDF, GOLFER_IK_URDF])
    def test_triangle_inequality_on_principal_moments(self, urdf_path: Path) -> None:
        root = ElementTree.parse(urdf_path).getroot()
        for link in root.findall("link"):
            if link.find("inertial") is None:
                continue
            lo, mid, hi = _principal_moments(_inertia_tensor(link))
            assert hi <= lo + mid + 1e-12, (
                f"{link.attrib['name']}: I_max {hi} > sum of others {lo + mid}"
            )

    def test_shank_inertias_match_canonical_spec(self, golfer_ik_root) -> None:
        """Both shanks: transverse moments equal (rod along Z), axial small."""
        for name in ("left_shank", "right_shank"):
            link = next(
                el for el in golfer_ik_root.findall("link") if el.attrib["name"] == name
            )
            ixx, iyy, izz, ixy, ixz, iyz = _inertia_tensor(link)
            assert (ixx, iyy, izz) == (0.0401, 0.0401, 0.0042), name
            assert (ixy, ixz, iyz) == (0.0, 0.0, 0.0), name


class TestExporterRejectsBadInertia:
    def test_triangle_violation_raises(self) -> None:
        from src.engines.physics_engines.pinocchio.python.dtack.utils.urdf_exporter import (  # noqa: E501
            URDFExporter,
        )

        exporter = URDFExporter.__new__(URDFExporter)
        body = {
            "mass": 3.53,
            "inertia": {
                "ixx": 0.0401,
                "iyy": 0.0042,
                "izz": 0.0042,
                "ixy": 0.0,
                "ixz": 0.0,
                "iyz": 0.0,
            },
        }
        with pytest.raises(ValueError, match="triangle"):
            exporter._generate_inertial(body)

    def test_nonpositive_moment_raises(self) -> None:
        from src.engines.physics_engines.pinocchio.python.dtack.utils.urdf_exporter import (  # noqa: E501
            URDFExporter,
        )

        exporter = URDFExporter.__new__(URDFExporter)
        body = {
            "mass": 1.0,
            "inertia": {
                "ixx": -0.1,
                "iyy": 0.01,
                "izz": 0.01,
                "ixy": 0.0,
                "ixz": 0.0,
                "iyz": 0.0,
            },
        }
        with pytest.raises(ValueError, match="positive"):
            exporter._generate_inertial(body)
