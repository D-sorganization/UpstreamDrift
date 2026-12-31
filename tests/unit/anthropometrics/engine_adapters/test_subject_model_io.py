"""Model-file contracts for synthetic rigid bodies. No engine is loaded."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from xml.etree.ElementTree import Element

import defusedxml.ElementTree as ET
import numpy as np
import pytest
from anthropometrics import SegmentProperties, SubjectAnthropometrics
from anthropometrics.engine_adapters._mjcf_io import (
    read_mjcf_subject,
    write_mjcf_subject,
)
from anthropometrics.engine_adapters._urdf_io import (
    read_urdf_subject,
    write_urdf_subject,
)

from ._assertions import assert_subjects_equal

pytestmark = pytest.mark.unit

_NS = {"ud": "https://upstream-drift.dev/anthropometrics"}


@pytest.fixture
def rig() -> SubjectAnthropometrics:
    # Three pairs of 1 kg points at +/-r about the centre of mass, in metres.
    # The inertia is trace(S) times the identity minus S, in kg m^2.
    offsets = np.array([[1, 2, -3], [3, 0, 0], [0, 1, 0]]) / 8
    second = 2 * (offsets.T @ offsets)
    frame = SegmentProperties(
        name="frame",
        body_part_id="assembly",
        length_m=1.0,
        mass_kg=6.0,
        com_xyz_m=np.array([-0.125, 0.0625, 0.456789123456789]),
        inertia_tensor=np.trace(second) * np.eye(3) - second,
        proximal_marker="A",
        distal_marker=None,
        source_method="point_pairs",
        source_subject_height_m=1.5,
        source_subject_mass_kg=6.0,
    )
    return SubjectAnthropometrics(
        subject_id="rig",
        height_m=1.5,
        mass_kg=6.0,
        segments=(("frame", frame),),
        source_method="synthetic",
    )


@pytest.fixture
def mjcf(tmp_path: Path, rig: SubjectAnthropometrics) -> Path:
    path = tmp_path / "rig.v1.xml"
    write_mjcf_subject(rig, path)
    return path


@pytest.fixture
def sidecar(mjcf: Path) -> Path:
    return mjcf.with_name("rig.v1.xml.meta.json")


@pytest.fixture
def urdf(tmp_path: Path, rig: SubjectAnthropometrics) -> Path:
    path = tmp_path / "rig.urdf"
    write_urdf_subject(rig, path)
    return path


def _find(root: Element, path: str) -> Element:
    node = root.find(path, _NS)
    assert node is not None, path
    return node


def _change_attribute(path: Path, tag: str, key: str, value: str | None) -> None:
    tree = ET.parse(path)
    node = _find(tree.getroot(), tag)
    if value is None:
        del node.attrib[key]
    else:
        node.set(key, value)
    tree.write(path)


def test_mjcf_writer_rejects_non_subject_before_writing(tmp_path: Path) -> None:
    error = pytest.raises(TypeError, write_mjcf_subject, None, tmp_path / "rig.xml")
    error.match("SubjectAnthropometrics")
    assert not list(tmp_path.iterdir())


def test_mjcf_inertia_and_companion(
    mjcf: Path, sidecar: Path, rig: SubjectAnthropometrics
) -> None:
    root = ET.parse(mjcf).getroot()
    body = _find(root, "worldbody/body")
    attrs = _find(body, "inertial").attrib
    assert float(attrs["mass"]) == 6.0
    assert list(map(float, attrs["pos"].split())) == [-0.125, 0.0625, 0.456789123456789]
    # MJCF lists diagonal entries first, then the signed xy, xz, yz terms.
    assert list(map(float, attrs["fullinertia"].split())) == [
        14 / 32,
        19 / 32,
        15 / 32,
        -2 / 32,
        3 / 32,
        6 / 32,
    ]
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert root.get("model") == data["subject_id"] == "rig"
    (segment,) = data["segments"]
    assert body.get("name") == segment["name"] == "frame"
    assert segment["length_m"] == 1.0
    assert_subjects_equal(read_mjcf_subject(mjcf), rig, rtol=0, atol=0)


def test_urdf_centroidal_inertia_and_sidecar(
    urdf: Path, rig: SubjectAnthropometrics
) -> None:
    root = ET.parse(urdf).getroot()
    metadata = _find(root, "ud:metadata")
    assert root.get("name") == metadata.get("subject_id") == "rig"
    assert metadata.get("schema_version") == "1"
    segment = _find(root, "link/ud:segment")
    assert segment.get("body_part_id") == "assembly"
    assert float(segment.attrib["length_m"]) == 1.0
    # The nonzero origin must not introduce a parallel-axis shift.
    inertia = _find(root, "link/inertial/inertia")
    assert {key: float(value) for key, value in inertia.items()} == {
        "ixx": 14 / 32,
        "ixy": -2 / 32,
        "ixz": 3 / 32,
        "iyy": 19 / 32,
        "iyz": 6 / 32,
        "izz": 15 / 32,
    }
    assert_subjects_equal(read_urdf_subject(urdf), rig, rtol=0, atol=0)


def test_mjcf_joins_by_name_when_xml_order_changes(
    tmp_path: Path, rig: SubjectAnthropometrics
) -> None:
    frame = replace(rig.segments[0][1], source_subject_mass_kg=8.0)
    cube = replace(
        frame,
        name="cube",
        body_part_id="insert",
        length_m=0.5,
        mass_kg=2.0,
        proximal_marker=None,
        com_xyz_m=np.zeros(3),
        inertia_tensor=np.eye(3) * (2.0 * 0.5**2 / 6),
    )
    record = replace(rig, mass_kg=8.0, segments=(("frame", frame), ("cube", cube)))
    path = tmp_path / "pair.xml"
    write_mjcf_subject(record, path)
    tree = ET.parse(path)
    world = _find(tree.getroot(), "worldbody")
    world[:] = world[::-1]
    tree.write(path)
    assert_subjects_equal(read_mjcf_subject(path), record)


def test_mjcf_rejects_empty_model(mjcf: Path, sidecar: Path) -> None:
    mjcf.write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["segments"] = []
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="no <body>"):
        read_mjcf_subject(mjcf)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("length_m", 0.0, "length_m.*positive"),
        ("length_m", 0.1, "com_xyz_m.*exceeds"),
        ("source_subject_mass_kg", "inf", "source_subject_mass_kg.*finite"),
    ],
)
def test_mjcf_rejects_invalid_segment_metadata(
    mjcf: Path, sidecar: Path, field: str, value: str | float, error: str
) -> None:
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["segments"][0][field] = value
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        read_mjcf_subject(mjcf)


def test_mjcf_rejects_duplicate_sidecar_name(mjcf: Path, sidecar: Path) -> None:
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["segments"] *= 2
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate segment name.*frame"):
        read_mjcf_subject(mjcf)


def test_mjcf_requires_inertial(mjcf: Path) -> None:
    tree = ET.parse(mjcf)
    body = _find(tree.getroot(), "worldbody/body")
    body.remove(_find(body, "inertial"))
    tree.write(mjcf)
    with pytest.raises(ValueError, match="frame.*missing <inertial>"):
        read_mjcf_subject(mjcf)


@pytest.mark.parametrize(
    ("attribute", "value", "error"),
    [
        ("mass", None, "missing required 'mass'"),
        ("fullinertia", None, "missing required 'fullinertia'"),
        ("pos", "1 2", "pos=.*3 components"),
        ("pos", "0 0 0 0", "pos=.*3 components"),
        ("fullinertia", "1 1 1 0 0", "fullinertia=.*6 components"),
        ("fullinertia", "1 1 1 0 0 0 0", "fullinertia=.*6 components"),
        ("mass", "unknown", "unknown"),
        ("pos", "0 unknown 0", "unknown"),
        ("fullinertia", "1 1 1 0 unknown 0", "unknown"),
        ("mass", "NaN", "mass_kg.*finite"),
        ("mass", "0", "mass_kg.*positive"),
        ("mass", "-1", "mass_kg.*positive"),
        ("pos", "0 inf 0", "com_xyz_m.*finite"),
        ("fullinertia", "1 1 1 0 0 -inf", "inertia_tensor.*finite"),
        # Equal positive diagonals alone are insufficient. The xy product
        # gives principal moments (-1, 1, 3) or (0.25, 1, 1.75).
        ("fullinertia", "1 1 1 2 0 0", "positive-definite"),
        ("fullinertia", "1 1 1 0.75 0 0", "triangle inequality"),
    ],
)
def test_mjcf_rejects_bad_inertial(
    mjcf: Path, attribute: str, value: str | None, error: str
) -> None:
    _change_attribute(mjcf, "worldbody/body/inertial", attribute, value)
    with pytest.raises(ValueError, match=error):
        read_mjcf_subject(mjcf)


def test_mjcf_requires_body_name(mjcf: Path) -> None:
    _change_attribute(mjcf, "worldbody/body", "name", None)
    with pytest.raises(ValueError, match="<body> missing required name"):
        read_mjcf_subject(mjcf)


@pytest.mark.parametrize(
    ("parent", "child", "error"),
    [
        (".", "link", "no <link>"),
        ("link", "ud:segment", "frame.*missing required <ud:segment>"),
        ("link", "inertial", "frame.*missing required <inertial>"),
    ],
)
def test_urdf_requires_elements(
    urdf: Path, parent: str, child: str, error: str
) -> None:
    tree = ET.parse(urdf)
    node = _find(tree.getroot(), parent)
    node.remove(_find(node, child))
    tree.write(urdf)
    with pytest.raises(ValueError, match=error):
        read_urdf_subject(urdf)


@pytest.mark.parametrize(
    ("tag", "attribute", "value", "error"),
    [
        ("link", "name", None, "<link>.*required attribute 'name'"),
        ("ud:metadata", "height_m", None, "<ud:metadata>.*'height_m'"),
        ("ud:metadata", "mass_kg", "nan", "mass_kg.*finite"),
        ("link/ud:segment", "length_m", None, "<ud:segment>.*'length_m'"),
        ("link/ud:segment", "length_m", "0", "length_m.*positive"),
        ("link/ud:segment", "length_m", "0.1", "com_xyz_m.*exceeds"),
        ("link/inertial/mass", "value", None, "<mass>.*required attribute 'value'"),
        ("link/inertial/mass", "value", "inf", "mass_kg.*finite"),
        ("link/inertial/origin", "xyz", "nan 0 0", "com_xyz_m.*finite"),
        ("link/inertial/inertia", "ixz", "-inf", "inertia_tensor.*finite"),
        ("link/inertial/inertia", "iyy", "-1", "positive-definite"),
        ("link/inertial/inertia", "izz", "2", "triangle inequality"),
    ],
)
def test_urdf_rejects_bad_fields(
    urdf: Path, tag: str, attribute: str, value: str | None, error: str
) -> None:
    _change_attribute(urdf, tag, attribute, value)
    with pytest.raises(ValueError, match=error):
        read_urdf_subject(urdf)
