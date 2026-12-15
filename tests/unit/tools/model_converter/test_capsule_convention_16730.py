"""Canonical capsule geometry convention (#16730).

The canonical spec stores capsule geometry as ``(radius, half_length)`` -- the
same convention MuJoCo uses for a capsule ``geom size`` -- so the cylindrical
section is ``2 * size[1]`` long.  The spec's own kinematic offsets and inertia
tensors corroborate the convention (see ``TestSpecCapsuleConvention``).

The exporters must honour it:

* MJCF passes ``(radius, half_length)`` through unchanged;
* URDF has no native capsule and substitutes a cylinder, so it writes
  ``2 * size[1]`` as the ``<cylinder length>``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import defusedxml.ElementTree as ET
import pytest

pytestmark = pytest.mark.unit


REPO_ROOT = Path(__file__).parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.model_converter.mjcf_exporter import export_mjcf
from tools.model_converter.schema_validator import (
    CanonicalModel,
    Geometry,
    ValidationError,
    validate_canonical_model,
)
from tools.model_converter.urdf_exporter import export_urdf

CANONICAL_YAML = (
    REPO_ROOT
    / "src"
    / "engines"
    / "physics_engines"
    / "pinocchio"
    / "models"
    / "spec"
    / "golfer_canonical.yaml"
)


@pytest.fixture(scope="module")
def canonical_model() -> CanonicalModel:
    return validate_canonical_model(CANONICAL_YAML)


@pytest.fixture(scope="module")
def mjcf_root(canonical_model: CanonicalModel) -> ET.Element:
    return ET.fromstring(export_mjcf(canonical_model))


@pytest.fixture(scope="module")
def urdf_root(canonical_model: CanonicalModel) -> ET.Element:
    return ET.fromstring(export_urdf(canonical_model))


def _capsule_geoms(model: CanonicalModel) -> dict[str, Geometry]:
    return {
        body.name: body.geometry
        for body in (model.root, *model.segments)
        if body.geometry.geom_type == "capsule"
    }


class TestSpecCapsuleConvention:
    """The canonical spec's own numbers prove size[1] is a half-length."""

    @pytest.mark.parametrize("side", ["right", "left"])
    def test_thigh_half_length_matches_shank_offset(
        self, canonical_model: CanonicalModel, side: str
    ) -> None:
        thigh = canonical_model.get_segment(f"{side}_thigh")
        shank = canonical_model.get_segment(f"{side}_shank")
        assert thigh is not None and shank is not None
        assert thigh.geometry.geom_type == "capsule"
        half_length = thigh.geometry.size[1]
        assert 2.0 * half_length == pytest.approx(abs(shank.origin.xyz[2]))

    @pytest.mark.parametrize(
        "segment_name",
        [
            "upper_arm_right",
            "upper_arm_left",
            "forearm_right",
            "forearm_left",
            "right_thigh",
            "left_thigh",
            "lumbar1",
        ],
    )
    def test_inertia_matches_declared_half_length(
        self, canonical_model: CanonicalModel, segment_name: str
    ) -> None:
        """Ixx = m(3r^2 + L^2)/12 for a cylinder of length L = 2 * size[1]."""
        seg = canonical_model.get_segment(segment_name)
        assert seg is not None
        assert seg.geometry.geom_type == "capsule"
        radius, half_length = seg.geometry.size[0], seg.geometry.size[1]
        radicand = 12.0 * seg.inertia.ixx / seg.mass - 3.0 * radius**2
        assert radicand > 0.0, segment_name
        implied_length = math.sqrt(radicand)
        assert implied_length == pytest.approx(2.0 * half_length, rel=0.12), (
            f"{segment_name}: inertia implies L={implied_length:.4f} m, "
            f"but 2 * size[1] = {2.0 * half_length:.4f} m"
        )


class TestExporterCapsuleConvention:
    """Both exporters must implement the documented half-length convention."""

    def test_mjcf_passes_canonical_half_length_through(
        self, canonical_model: CanonicalModel, mjcf_root: ET.Element
    ) -> None:
        capsules = _capsule_geoms(canonical_model)
        checked = 0
        for name, geom in capsules.items():
            body = mjcf_root.find(f".//body[@name='{name}']")
            assert body is not None, name
            geom_elem = body.find("geom")
            assert geom_elem is not None, name
            assert geom_elem.attrib.get("type") == "capsule", name
            radius, half_length = (float(v) for v in geom_elem.attrib["size"].split())
            assert radius == pytest.approx(geom.size[0]), name
            assert half_length == pytest.approx(geom.size[1]), name
            checked += 1
        assert checked == len(capsules)
        assert checked > 0

    def test_urdf_writes_twice_canonical_half_length_as_cylinder(
        self, canonical_model: CanonicalModel, urdf_root: ET.Element
    ) -> None:
        capsules = _capsule_geoms(canonical_model)
        checked = 0
        for name, geom in capsules.items():
            link = urdf_root.find(f".//link[@name='{name}']")
            assert link is not None, name
            cylinder = link.find(".//visual/geometry/cylinder")
            assert cylinder is not None, name
            assert float(cylinder.attrib["radius"]) == pytest.approx(geom.size[0]), name
            assert float(cylinder.attrib["length"]) == pytest.approx(
                2.0 * geom.size[1]
            ), name
            checked += 1
        assert checked == len(capsules)
        assert checked > 0

    def test_mjcf_half_length_matches_urdf_cylinder_length(
        self,
        canonical_model: CanonicalModel,
        mjcf_root: ET.Element,
        urdf_root: ET.Element,
    ) -> None:
        checked = 0
        for name in _capsule_geoms(canonical_model):
            mjcf_geom = mjcf_root.find(f".//body[@name='{name}']/geom")
            assert mjcf_geom is not None, name
            assert mjcf_geom.attrib.get("type") == "capsule", name
            radius, half_length = (float(v) for v in mjcf_geom.attrib["size"].split())
            cylinder = urdf_root.find(
                f".//link[@name='{name}']//visual/geometry/cylinder"
            )
            assert cylinder is not None, name
            assert float(cylinder.attrib["radius"]) == pytest.approx(radius), name
            assert float(cylinder.attrib["length"]) == pytest.approx(
                2.0 * half_length
            ), name
            checked += 1
        assert checked == len(_capsule_geoms(canonical_model))
        assert checked > 0


def _with_segment_geometry(
    model: CanonicalModel, segment_name: str, geometry: Geometry
) -> CanonicalModel:
    from dataclasses import replace

    segments = tuple(
        replace(seg, geometry=geometry) if seg.name == segment_name else seg
        for seg in model.segments
    )
    return replace(model, segments=segments)


class TestCylinderConvention:
    """Cylinders share the capsule half-length convention (review advisory).

    Canonical cylinder ``size`` is ``(radius, half_length)`` -- MuJoCo's
    cylinder convention -- so MJCF passes it through and URDF writes
    ``2 * size[1]`` as the ``<cylinder length>``, exactly like capsules.
    """

    def test_urdf_writes_twice_canonical_half_length_as_cylinder(
        self, canonical_model: CanonicalModel
    ) -> None:
        model = _with_segment_geometry(
            canonical_model, "right_thigh", Geometry("cylinder", (0.06, 0.215))
        )
        root = ET.fromstring(export_urdf(model))
        cylinder = root.find(".//link[@name='right_thigh']//visual/geometry/cylinder")
        assert cylinder is not None
        assert float(cylinder.attrib["radius"]) == pytest.approx(0.06)
        assert float(cylinder.attrib["length"]) == pytest.approx(0.43)

    def test_mjcf_passes_canonical_half_length_through(
        self, canonical_model: CanonicalModel
    ) -> None:
        model = _with_segment_geometry(
            canonical_model, "right_thigh", Geometry("cylinder", (0.06, 0.215))
        )
        root = ET.fromstring(export_mjcf(model))
        geom = root.find(".//body[@name='right_thigh']/geom")
        assert geom is not None
        assert geom.attrib.get("type") == "cylinder"
        radius, half_length = (float(v) for v in geom.attrib["size"].split())
        assert radius == pytest.approx(0.06)
        assert half_length == pytest.approx(0.215)


class TestMalformedGeometryRejected:
    """Degenerate geom sizes fail closed instead of exporting defaults."""

    @pytest.mark.parametrize(
        "geometry",
        [
            Geometry("capsule", (0.06,)),
            Geometry("capsule", (0.06, -0.1)),
            Geometry("cylinder", (0.06, 0.0)),
            Geometry("box", (0.1, 0.1)),
            Geometry("sphere", ()),
            Geometry("mesh", (0.1, 0.2)),
        ],
    )
    def test_urdf_exporter_rejects_malformed_geometry(
        self, canonical_model: CanonicalModel, geometry: Geometry
    ) -> None:
        model = _with_segment_geometry(canonical_model, "right_thigh", geometry)
        with pytest.raises(ValueError, match="right_thigh|size|type|finite|positive"):
            export_urdf(model)

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda geom: geom.update(size=[0.05]),
            lambda geom: geom.update(size=[0.05, -0.1]),
            lambda geom: geom.update(type="mesh", size=[0.1, 0.2]),
        ],
    )
    def test_schema_rejects_malformed_geometry(self, mutate) -> None:
        import yaml

        data = yaml.safe_load(CANONICAL_YAML.read_text(encoding="utf-8"))
        mutate(data["segments"][0]["geometry"])
        with pytest.raises(ValidationError):
            validate_canonical_model(data)

    def test_schema_rejects_short_box_geometry(self) -> None:
        import yaml

        data = yaml.safe_load(CANONICAL_YAML.read_text(encoding="utf-8"))
        box_geom = next(
            seg["geometry"]
            for seg in data["segments"]
            if seg["geometry"]["type"] == "box"
        )
        box_geom["size"] = [0.1, 0.1]
        with pytest.raises(ValidationError):
            validate_canonical_model(data)
