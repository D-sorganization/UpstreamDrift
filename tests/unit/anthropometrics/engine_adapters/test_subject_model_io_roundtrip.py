"""Round-trip and sidecar-consistency tests for MJCF/URDF subject IO.

Contracts enforced here (issues #18262, #18263, synthetic data only):

* Hand-size overrides written by either writer survive a round-trip.
* A segment whose lookup key differs from ``SegmentProperties.name``
  round-trips with both values preserved (key != name is allowed).
* MJCF reader rejects a ``<body>`` absent from the sidecar, a repeated
  ``<body>`` name, and a sidecar ``subject_id`` that disagrees with the
  XML ``model`` attribute.
* An incomplete sidecar record raises a contextual ``ValueError``
  naming the missing field, segment, and sidecar file — never a raw
  ``KeyError``.
* Malformed sidecar/URDF values (bool, NaN/inf, wrong type, empty
  ``segment_name``) raise a contextual ``ValueError`` naming the field.
* MJCF bodies nested below a listed body, in a second ``<worldbody>``,
  or carrying a second ``<inertial>`` are rejected, never dropped.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import defusedxml.ElementTree as DefusedET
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


def _subject() -> SubjectAnthropometrics:
    props = SegmentProperties(
        name="block",
        body_part_id="block",
        length_m=0.30,
        proximal_marker=None,
        distal_marker=None,
        mass_kg=6.0,
        com_xyz_m=np.array([0.0, 0.0, 0.15]),
        inertia_tensor=np.diag([0.01, 0.01, 0.002]),
        source_method="unit_test",
        source_subject_height_m=1.80,
        source_subject_mass_kg=75.0,
    )
    return SubjectAnthropometrics(
        subject_id="rig",
        height_m=1.80,
        mass_kg=75.0,
        segments=(("slot", props),),
        source_method="unit_test",
        sex="unspecified",
        age_years=None,
        hand_length_m=0.2,
        hand_breadth_m=0.09,
    )


def _assert_roundtrip(restored: SubjectAnthropometrics) -> None:
    assert restored.hand_length_m == pytest.approx(0.2)
    assert restored.hand_breadth_m == pytest.approx(0.09)
    ((key, props),) = restored.segments
    assert key == "slot"
    assert props.name == "block"


@pytest.mark.unit
def test_mjcf_roundtrip_preserves_hand_and_segment_name(tmp_path: Path) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)
    _assert_roundtrip(read_mjcf_subject(out))


@pytest.mark.unit
def test_urdf_roundtrip_preserves_hand_and_segment_name(tmp_path: Path) -> None:
    out = tmp_path / "rig.urdf"
    write_urdf_subject(_subject(), out)
    _assert_roundtrip(read_urdf_subject(out))


def _add_body(worldbody, name: str, fullinertia: str) -> None:
    # Elements parsed via defusedxml are stdlib elements; makeelement
    # builds fixtures without importing xml.etree (semgrep use-defused-xml).
    body = worldbody.makeelement("body", {"name": name})
    body.append(
        worldbody.makeelement(
            "inertial",
            {"pos": "0 0 0", "mass": "3.0", "fullinertia": fullinertia},
        )
    )
    worldbody.append(body)


def _mutate_mjcf_xml(path: Path, mutate) -> None:
    tree = DefusedET.parse(str(path))
    mutate(tree.getroot())
    tree.write(str(path), encoding="utf-8", xml_declaration=True)


def _load_sidecar(path: Path) -> dict:
    return json.loads(path.with_suffix(path.suffix + ".meta.json").read_text("utf-8"))


def _save_sidecar(path: Path, data: dict) -> None:
    path.with_suffix(path.suffix + ".meta.json").write_text(
        json.dumps(data), encoding="utf-8"
    )


@pytest.mark.unit
def test_mjcf_unlisted_body_rejected(tmp_path: Path) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)

    def add_extra(root) -> None:
        _add_body(root.find("worldbody"), "extra", "0.01 0.01 0.002 0 0 0")

    _mutate_mjcf_xml(out, add_extra)
    with pytest.raises(ValueError, match="extra"):
        read_mjcf_subject(out)


@pytest.mark.unit
@pytest.mark.parametrize(
    "where,field,value",
    [
        ("top", "hand_breadth_m", float("nan")),
        ("top", "hand_breadth_m", float("inf")),
        ("top", "hand_breadth_m", 0),
        ("top", "hand_length_m", []),
        ("top", "hand_length_m", "abc"),
        ("top", "hand_length_m", True),
        ("top", "height_m", None),
        ("top", "mass_kg", [75]),
        ("top", "age_years", []),
        ("top", "sex", []),
        ("top", "subject_id", []),
        ("seg", "length_m", None),
        ("seg", "length_m", True),
        ("seg", "source_subject_mass_kg", {}),
        ("seg", "name", ["slot"]),
        ("seg", "segment_name", ""),
        ("seg", "segment_name", None),
        ("seg", "segment_name", 123),
        ("seg", "segment_name", ["a"]),
        ("seg", "segment_name", False),
    ],
)
def test_mjcf_bad_sidecar_value_rejected_contextually(
    tmp_path: Path, where: str, field: str, value: object
) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)
    data = _load_sidecar(out)
    (data if where == "top" else data["segments"][0])[field] = value
    _save_sidecar(out, data)
    with pytest.raises(ValueError, match=re.escape(field)):
        read_mjcf_subject(out)


_EXTRA_BODY = (
    '<body name="extra"><inertial pos="0 0 0" mass="3.0" '
    'fullinertia="0.01 0.01 0.002 0 0 0"/></body>'
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "old,new",
    [
        ("</body>", _EXTRA_BODY + "</body>"),
        ("</mujoco>", "<worldbody>" + _EXTRA_BODY + "</worldbody></mujoco>"),
    ],
)
def test_mjcf_hidden_body_rejected(tmp_path: Path, old: str, new: str) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)
    out.write_text(
        out.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="extra"):
        read_mjcf_subject(out)


@pytest.mark.unit
def test_mjcf_second_worldbody_duplicate_slot_rejected(tmp_path: Path) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)

    def duplicate(root) -> None:
        worldbody = root.makeelement("worldbody", {})
        root.append(worldbody)
        _add_body(worldbody, "slot", "0.005 0.005 0.001 0 0 0")

    _mutate_mjcf_xml(out, duplicate)
    with pytest.raises(ValueError, match="slot"):
        read_mjcf_subject(out)


@pytest.mark.unit
def test_mjcf_second_inertial_rejected(tmp_path: Path) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)

    def add_second_inertial(root) -> None:
        body = root.find("worldbody").find("body")
        body.append(
            body.makeelement(
                "inertial",
                {"pos": "0 0 0", "mass": "1.0", "fullinertia": "0.01 0.01 0.002 0 0 0"},
            )
        )

    _mutate_mjcf_xml(out, add_second_inertial)
    with pytest.raises(ValueError, match="slot"):
        read_mjcf_subject(out)


@pytest.mark.unit
@pytest.mark.parametrize(
    "attr,value",
    [
        ("hand_breadth_m", "nan"),
        ("hand_breadth_m", "-0.1"),
        ("hand_breadth_m", "inf"),
        ("hand_length_m", "abc"),
        ("height_m", "nan"),
        ("segment_name", ""),
    ],
)
def test_urdf_bad_value_rejected_contextually(
    tmp_path: Path, attr: str, value: str
) -> None:
    out = tmp_path / "rig.urdf"
    write_urdf_subject(_subject(), out)
    text = re.sub(
        f' {attr}="[^"]*"', f' {attr}="{value}"', out.read_text(encoding="utf-8")
    )
    out.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(attr)):
        read_urdf_subject(out)


@pytest.mark.unit
def test_mjcf_duplicate_body_rejected(tmp_path: Path) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)

    def duplicate(root) -> None:
        _add_body(root.find("worldbody"), "slot", "0.005 0.005 0.001 0 0 0")

    _mutate_mjcf_xml(out, duplicate)
    with pytest.raises(ValueError, match="slot"):
        read_mjcf_subject(out)


@pytest.mark.unit
def test_mjcf_mismatched_subject_id_rejected(tmp_path: Path) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)
    sidecar = _load_sidecar(out)
    sidecar["subject_id"] = "other"
    _save_sidecar(out, sidecar)
    with pytest.raises(ValueError, match="subject"):
        read_mjcf_subject(out)


@pytest.mark.unit
def test_mjcf_incomplete_sidecar_segment_raises_contextual_error(
    tmp_path: Path,
) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)
    sidecar = _load_sidecar(out)
    del sidecar["segments"][0]["length_m"]
    _save_sidecar(out, sidecar)
    with pytest.raises(ValueError, match="length_m"):
        read_mjcf_subject(out)


@pytest.mark.unit
def test_mjcf_incomplete_sidecar_top_level_raises_contextual_error(
    tmp_path: Path,
) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)
    sidecar = _load_sidecar(out)
    del sidecar["height_m"]
    _save_sidecar(out, sidecar)
    with pytest.raises(ValueError, match="height_m"):
        read_mjcf_subject(out)


@pytest.mark.unit
@pytest.mark.parametrize("field", ["hand_length_m", "hand_breadth_m"])
def test_mjcf_null_hand_value_rejected(tmp_path: Path, field: str) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)
    data = _load_sidecar(out)
    data[field] = None
    _save_sidecar(out, data)
    with pytest.raises(ValueError, match=field):
        read_mjcf_subject(out)


@pytest.mark.unit
def test_mjcf_null_age_years_still_accepted(tmp_path: Path) -> None:
    out = tmp_path / "rig.xml"
    write_mjcf_subject(_subject(), out)
    data = _load_sidecar(out)
    data["age_years"] = None
    _save_sidecar(out, data)
    assert read_mjcf_subject(out).age_years is None
