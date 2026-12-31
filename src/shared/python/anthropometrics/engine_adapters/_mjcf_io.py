"""Shared MJCF emit / parse for MyoSuite (MuJoCo) adapter.

MJCF is MuJoCo's native XML format. It expresses inertial
properties on a ``<body>`` via two child elements::

    <body name="seg">
      <inertial pos="cx cy cz" mass="m" fullinertia="ixx iyy izz ixy ixz iyz"/>
    </body>

MuJoCo's XML parser is strict and rejects unknown namespaces or
attributes on the ``<mujoco>`` root, so we **cannot** embed the
canonical anthropometric metadata as a namespaced sidecar element
the way the URDF emitter does. Instead, the writer emits a
sidecar JSON file alongside the ``.xml`` (sharing its stem) that
carries the per-segment metadata required to reconstruct the full
:class:`SubjectAnthropometrics`. The MJCF itself remains
mujoco-loadable; the sidecar lets the reader recover canonical
metadata losslessly.
"""

from __future__ import annotations

import json
import math

# stdlib ElementTree builds the MJCF document (Element/SubElement/write);
# defusedxml parses untrusted input and refuses XXE / entity expansion
# (issue #6927). defusedxml does not expose Element/SubElement, so building
# and parsing use separate imports.
import xml.etree.ElementTree as ET  # noqa: S405  # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml  # build-only; parse via DefusedET
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as DefusedET

import numpy as np

from .._subject_anthropometrics import SubjectAnthropometrics
from ..segment_properties import SegmentProperties

_FLOAT_FMT = repr


# --------------------------------------------------------------------------- #
# Path helpers.                                                               #
# --------------------------------------------------------------------------- #
def _sidecar_path(mjcf_path: Path) -> Path:
    return mjcf_path.with_suffix(mjcf_path.suffix + ".meta.json")


# --------------------------------------------------------------------------- #
# Writer.                                                                     #
# --------------------------------------------------------------------------- #
def write_mjcf_subject(anthro: SubjectAnthropometrics, output_path: Path) -> None:
    """Write *anthro* as an MJCF document plus a sidecar JSON.

    The sidecar JSON is written next to *output_path* with the
    suffix ``<mjcf>.meta.json`` (e.g. ``subject.xml`` →
    ``subject.xml.meta.json``).
    """
    if not isinstance(anthro, SubjectAnthropometrics):
        raise TypeError(
            f"anthro must be a SubjectAnthropometrics, got {type(anthro).__name__}"
        )
    output_path = Path(output_path)
    mujoco = ET.Element("mujoco", {"model": anthro.subject_id})
    worldbody = ET.SubElement(mujoco, "worldbody")

    seg_meta_payload: list[dict[str, Any]] = []
    for seg_name, props in anthro.segments:
        body = ET.SubElement(worldbody, "body", {"name": seg_name})
        cx, cy, cz = (float(v) for v in props.com_xyz_m.tolist())
        tensor = props.inertia_tensor
        ET.SubElement(
            body,
            "inertial",
            {
                "pos": (f"{_FLOAT_FMT(cx)} {_FLOAT_FMT(cy)} {_FLOAT_FMT(cz)}"),
                "mass": _FLOAT_FMT(float(props.mass_kg)),
                # MuJoCo fullinertia order: ixx iyy izz ixy ixz iyz
                "fullinertia": " ".join(
                    _FLOAT_FMT(float(v))
                    for v in (
                        tensor[0, 0],
                        tensor[1, 1],
                        tensor[2, 2],
                        tensor[0, 1],
                        tensor[0, 2],
                        tensor[1, 2],
                    )
                ),
            },
        )
        seg_meta_payload.append(
            {
                "name": seg_name,
                "segment_name": props.name,
                "body_part_id": props.body_part_id,
                "length_m": float(props.length_m),
                "proximal_marker": props.proximal_marker,
                "distal_marker": props.distal_marker,
                "source_method": props.source_method,
                "source_subject_height_m": float(props.source_subject_height_m),
                "source_subject_mass_kg": float(props.source_subject_mass_kg),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mujoco).write(output_path, encoding="utf-8", xml_declaration=True)

    sidecar = {
        "schema_version": 1,
        "subject_id": anthro.subject_id,
        "height_m": float(anthro.height_m),
        "mass_kg": float(anthro.mass_kg),
        "sex": anthro.sex,
        "source_method": anthro.source_method,
        "age_years": (None if anthro.age_years is None else float(anthro.age_years)),
        "hand_length_m": float(anthro.hand_length_m),  # type: ignore[arg-type]
        "hand_breadth_m": float(anthro.hand_breadth_m),  # type: ignore[arg-type]
        "segments": seg_meta_payload,
    }
    _sidecar_path(output_path).write_text(
        json.dumps(sidecar, indent=2, allow_nan=False), encoding="utf-8"
    )


# --------------------------------------------------------------------------- #
# Reader.                                                                     #
# --------------------------------------------------------------------------- #
def _load_sidecar(sidecar_path: Path) -> dict[str, Any]:
    """Load and type-check the MJCF sidecar JSON object."""
    if not sidecar_path.exists():
        raise ValueError(
            f"MJCF subject sidecar JSON not found at {sidecar_path} (the "
            "MyoSuite/MJCF reader requires the .meta.json companion written "
            "by the matching writer)"
        )
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"MJCF sidecar JSON at {sidecar_path} is malformed: {exc}"
        ) from exc
    if not isinstance(sidecar, dict):
        raise ValueError(f"MJCF sidecar at {sidecar_path} must be a JSON object")
    return sidecar


def _where(segment: str | None) -> str:
    return f" segment {segment!r}" if segment is not None else ""


def _sidecar_number(
    value: Any,
    field: str,
    sidecar_path: Path,
    segment: str | None = None,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    """Coerce a sidecar JSON value to a finite float, contextually."""
    where = _where(segment)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"MJCF sidecar{where} field {field!r} must be a finite number "
            f"in {sidecar_path}, got {value!r}"
        )
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            f"MJCF sidecar{where} field {field!r} must be a finite number "
            f"in {sidecar_path}, got {value!r}"
        ) from exc
    if (
        not math.isfinite(number)
        or (positive and number <= 0)
        or (nonnegative and number < 0)
    ):
        bound = "positive" if positive else "non-negative" if nonnegative else "finite"
        raise ValueError(
            f"MJCF sidecar{where} field {field!r} must be a finite {bound} "
            f"number in {sidecar_path}, got {value!r}"
        )
    return number


def _sidecar_str(
    value: Any,
    field: str,
    sidecar_path: Path,
    segment: str | None = None,
) -> str:
    """Require a non-empty string sidecar value, contextually."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"MJCF sidecar{_where(segment)} field {field!r} must be a "
            f"non-empty string in {sidecar_path}, got {value!r}"
        )
    return value


def _sidecar_optional_str(
    value: Any,
    field: str,
    sidecar_path: Path,
    segment: str | None = None,
) -> str | None:
    if value is None:
        return None
    return _sidecar_str(value, field, sidecar_path, segment)


def _xml_number(text: str, field: str, seg_name: str, input_path: Path) -> float:
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(
            f"<inertial> field {field!r} for {seg_name!r} must be a finite "
            f"number in {input_path}, got {text!r}"
        ) from exc
    if not math.isfinite(number):
        raise ValueError(
            f"<inertial> field {field!r} for {seg_name!r} must be a finite "
            f"number in {input_path}, got {text!r}"
        )
    return number


def _inertial_by_name(root: Any, input_path: Path) -> dict[str, dict[str, str]]:
    """Index ``<inertial>`` attributes by ``<body>`` name, rejecting dupes.

    Bodies are collected from every ``<worldbody>``; a ``<body>`` that is
    not a direct child of one (nested, or outside any ``<worldbody>``) is
    rejected rather than silently dropped, as is a second ``<inertial>``.
    """
    worldbodies = root.findall("worldbody")
    if not worldbodies:
        raise ValueError(f"MJCF subject file is missing <worldbody> in {input_path}")
    inertial_by_name: dict[str, dict[str, str]] = {}
    direct_ids: set[int] = set()
    for worldbody in worldbodies:
        for body in worldbody.findall("body"):
            direct_ids.add(id(body))
            seg_name = body.get("name")
            if seg_name is None:
                raise ValueError(f"<body> missing required name in {input_path}")
            inertials = body.findall("inertial")
            if not inertials:
                raise ValueError(
                    f"<body name={seg_name!r}> missing <inertial> in {input_path}"
                )
            if len(inertials) > 1:
                raise ValueError(
                    f"<body name={seg_name!r}> has {len(inertials)} <inertial> "
                    f"elements in {input_path}; expected exactly one"
                )
            if seg_name in inertial_by_name:
                raise ValueError(
                    f"duplicate MJCF <body name={seg_name!r}> in {input_path}"
                )
            inertial_by_name[seg_name] = inertials[0].attrib
    for body in root.iter("body"):
        if id(body) not in direct_ids:
            raise ValueError(
                f"MJCF <body name={body.get('name')!r}> is not a direct child "
                f"of a <worldbody> in {input_path} (nested/unlisted body "
                f"{body.get('name')!r} rejected, not dropped)"
            )
    return inertial_by_name


def _checked_sidecar_names(
    sidecar: dict[str, Any],
    inertial_by_name: dict[str, dict[str, str]],
    sidecar_path: Path,
    input_path: Path,
    model_name: str | None,
) -> list[str]:
    """Validate sidecar/XML identity and return the listed segment names."""
    _require_sidecar_fields(
        sidecar,
        ("subject_id", "height_m", "mass_kg", "source_method", "segments"),
        sidecar_path,
    )
    _sidecar_str(sidecar["subject_id"], "subject_id", sidecar_path)
    _sidecar_str(sidecar["source_method"], "source_method", sidecar_path)
    if model_name is not None and model_name != sidecar["subject_id"]:
        raise ValueError(
            f"MJCF subject_id mismatch: sidecar subject_id "
            f"{sidecar['subject_id']!r} does not match XML model "
            f"{model_name!r} in {input_path} (sidecar {sidecar_path})"
        )
    if not isinstance(sidecar["segments"], list):
        raise ValueError(f"MJCF sidecar 'segments' must be a list in {sidecar_path}")
    sidecar_names: list[str] = []
    for seg_meta in sidecar["segments"]:
        if not isinstance(seg_meta, dict) or "name" not in seg_meta:
            raise ValueError(
                f"MJCF sidecar segment record missing required field 'name' "
                f"in {sidecar_path}"
            )
        _sidecar_str(seg_meta["name"], "name", sidecar_path)
        if seg_meta["name"] in sidecar_names:
            raise ValueError(
                f"duplicate segment {seg_meta['name']!r} in MJCF sidecar {sidecar_path}"
            )
        sidecar_names.append(seg_meta["name"])
    for seg_name in sidecar_names:
        if seg_name not in inertial_by_name:
            raise ValueError(
                f"sidecar references segment {seg_name!r} not present "
                f"in MJCF {input_path}"
            )
    unlisted = sorted(set(inertial_by_name) - set(sidecar_names))
    if unlisted:
        raise ValueError(
            f"MJCF <body> element(s) {unlisted!r} not listed in sidecar "
            f"{sidecar_path} for {input_path}"
        )
    return sidecar_names


def _inertial_dynamics(
    attrs: dict[str, str], seg_name: str, input_path: Path
) -> tuple[float, np.ndarray, np.ndarray]:
    """Parse mass, centre of mass, and inertia tensor from ``<inertial>`` attrs."""
    pos_parts = attrs.get("pos", "0 0 0").split()
    if len(pos_parts) != 3:
        raise ValueError(f"<inertial pos=...> must have 3 components for {seg_name!r}")
    com = np.asarray(
        [_xml_number(p, "pos", seg_name, input_path) for p in pos_parts], dtype=float
    )
    if "mass" not in attrs:
        raise ValueError(f"<inertial> for {seg_name!r} missing required 'mass'")
    if "fullinertia" not in attrs:
        raise ValueError(f"<inertial> for {seg_name!r} missing required 'fullinertia'")
    fi_parts = attrs["fullinertia"].split()
    if len(fi_parts) != 6:
        raise ValueError(
            f"<inertial fullinertia=...> for {seg_name!r} requires 6 "
            f"components, got {attrs['fullinertia']!r}"
        )
    ixx, iyy, izz, ixy, ixz, iyz = (
        _xml_number(p, "fullinertia", seg_name, input_path) for p in fi_parts
    )
    tensor = np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
        dtype=float,
    )
    mass_kg = _xml_number(attrs["mass"], "mass", seg_name, input_path)
    return mass_kg, com, tensor


def _segment_from_meta(
    seg_meta: dict[str, Any],
    inertial_by_name: dict[str, dict[str, str]],
    sidecar_path: Path,
    input_path: Path,
) -> tuple[str, SegmentProperties]:
    """Build one segment from its sidecar record and ``<inertial>`` attrs."""
    seg_name = seg_meta["name"]
    _require_sidecar_fields(
        seg_meta,
        (
            "body_part_id",
            "length_m",
            "proximal_marker",
            "distal_marker",
            "source_method",
            "source_subject_height_m",
            "source_subject_mass_kg",
        ),
        sidecar_path,
        segment=seg_name,
    )
    if seg_name not in inertial_by_name:
        raise ValueError(
            f"sidecar references segment {seg_name!r} not present in MJCF {input_path}"
        )
    # A present segment_name must be a non-empty string; fall back to the
    # lookup key only when the field is absent (legacy sidecars).
    segment_name = (
        seg_name
        if "segment_name" not in seg_meta
        else _sidecar_str(
            seg_meta["segment_name"], "segment_name", sidecar_path, seg_name
        )
    )
    mass_kg, com, tensor = _inertial_dynamics(
        inertial_by_name[seg_name], seg_name, input_path
    )
    try:
        props = SegmentProperties(
            name=segment_name,
            body_part_id=_sidecar_str(
                seg_meta["body_part_id"], "body_part_id", sidecar_path, seg_name
            ),
            length_m=_sidecar_number(
                seg_meta["length_m"], "length_m", sidecar_path, seg_name, positive=True
            ),
            proximal_marker=_sidecar_optional_str(
                seg_meta["proximal_marker"],
                "proximal_marker",
                sidecar_path,
                seg_name,
            ),
            distal_marker=_sidecar_optional_str(
                seg_meta["distal_marker"], "distal_marker", sidecar_path, seg_name
            ),
            mass_kg=mass_kg,
            com_xyz_m=com,
            inertia_tensor=tensor,
            source_method=_sidecar_str(
                seg_meta["source_method"], "source_method", sidecar_path, seg_name
            ),
            source_subject_height_m=_sidecar_number(
                seg_meta["source_subject_height_m"],
                "source_subject_height_m",
                sidecar_path,
                seg_name,
                positive=True,
            ),
            source_subject_mass_kg=_sidecar_number(
                seg_meta["source_subject_mass_kg"],
                "source_subject_mass_kg",
                sidecar_path,
                seg_name,
                positive=True,
            ),
        )
    except TypeError as exc:
        raise ValueError(
            f"MJCF sidecar segment {seg_name!r} record is invalid "
            f"in {sidecar_path}: {exc}"
        ) from exc
    return seg_name, props


def read_mjcf_subject(input_path: Path) -> SubjectAnthropometrics:
    """Reverse of :func:`write_mjcf_subject`."""
    input_path = Path(input_path)
    sidecar_path = _sidecar_path(input_path)
    sidecar = _load_sidecar(sidecar_path)

    tree = DefusedET.parse(str(input_path))
    root = tree.getroot()
    if root.tag != "mujoco":
        raise ValueError(
            f"expected MJCF root <mujoco>, got <{root.tag}> in {input_path}"
        )
    inertial_by_name = _inertial_by_name(root, input_path)
    _checked_sidecar_names(
        sidecar, inertial_by_name, sidecar_path, input_path, root.get("model")
    )

    segments: list[tuple[str, SegmentProperties]] = [
        _segment_from_meta(seg_meta, inertial_by_name, sidecar_path, input_path)
        for seg_meta in sidecar["segments"]
    ]

    if not segments:
        raise ValueError(f"MJCF subject file has no <body> elements in {input_path}")

    def _optional_number(
        field: str, *, positive: bool = False, nonnegative: bool = False
    ) -> float | None:
        if sidecar.get(field) is None:
            return None
        return _sidecar_number(
            sidecar[field],
            field,
            sidecar_path,
            positive=positive,
            nonnegative=nonnegative,
        )

    def _hand_number(field: str) -> float | None:
        # Only an absent hand field means "derive the default" (legacy
        # sidecars). A present value, including null, must validate.
        if field not in sidecar:
            return None
        return _sidecar_number(sidecar[field], field, sidecar_path, positive=True)

    try:
        return SubjectAnthropometrics(
            subject_id=_sidecar_str(sidecar["subject_id"], "subject_id", sidecar_path),
            height_m=_sidecar_number(
                sidecar["height_m"], "height_m", sidecar_path, positive=True
            ),
            mass_kg=_sidecar_number(
                sidecar["mass_kg"], "mass_kg", sidecar_path, positive=True
            ),
            segments=tuple(segments),
            source_method=_sidecar_str(
                sidecar["source_method"], "source_method", sidecar_path
            ),
            age_years=_optional_number("age_years", nonnegative=True),
            sex=_sidecar_str(sidecar.get("sex", "unspecified"), "sex", sidecar_path),
            hand_length_m=_hand_number("hand_length_m"),
            hand_breadth_m=_hand_number("hand_breadth_m"),
        )
    except TypeError as exc:
        raise ValueError(
            f"MJCF sidecar record is invalid in {sidecar_path}: {exc}"
        ) from exc


def _require_sidecar_fields(
    record: dict[str, Any],
    fields: tuple[str, ...],
    sidecar_path: Path,
    *,
    segment: str | None = None,
) -> None:
    """Raise a contextual ``ValueError`` for the first missing field."""
    for field in fields:
        if field not in record:
            where = f" segment {segment!r}" if segment is not None else ""
            raise ValueError(
                f"MJCF sidecar{where} record missing required field "
                f"{field!r} in {sidecar_path}"
            )
