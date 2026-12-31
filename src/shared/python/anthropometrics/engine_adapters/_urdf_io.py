"""Shared URDF emit / parse logic for URDF-consuming engine adapters.

URDF is the native exchange format for several physics engines
(Drake, Pinocchio) and an accepted ingestion format for others
(MyoSuite via mujoco_to_urdf flows). To avoid duplicating the
serialisation logic in every adapter we collect it here and reuse
the existing low-level :func:`write_urdf_inertial` /
:func:`read_urdf_inertial` helpers.

The on-disk schema is::

    <robot name="<subject_id>">
        <ud:metadata
            schema_version="1"
            model_kind="metadata_only"
            subject_id="..."
            height_m="..." mass_kg="..." sex="..."
            age_years="..."             # optional
            source_method="..."
            xmlns:ud="..."/>
        <link name="<segment_name>">
            <ud:segment
                body_part_id="..." length_m="..."
                proximal_marker="..." distal_marker="..."
                source_method="..."
                source_subject_height_m="..."
                source_subject_mass_kg="..."/>
            <inertial> ... </inertial>
        </link>
        <joint name="<a>_<b>" type="fixed"> ... </joint>
        <!-- additional <link> and <joint> elements -->
    </robot>

The ``<ud:metadata>`` and ``<ud:segment>`` sidecar elements are in
a custom XML namespace so other URDF consumers ignore them while
this package's reader recovers the full :class:`SubjectAnthropometrics`
without information loss.

**The emitted document is metadata-only, not a dynamics model.** The
``<joint>`` elements exist solely so a multi-segment export is a
single-root URDF (issue #16314): every one of them is ``type="fixed"``
with a zero ``<origin>``, because a :class:`SubjectAnthropometrics`
carries no joint topology — no axes, no ranges, no segment offsets. An
engine that loads the file reports no error and assembles a rigid,
zero-degrees-of-freedom blob in which every segment sits at the same
point, so the failure is silent rather than loud. Call
:func:`require_dynamics_ready_urdf` before handing any URDF to a
Drake / Pinocchio / MuJoCo loader, and build the kinematic tree from
the recovered record when an articulated model is wanted.
"""

from __future__ import annotations

import math

# stdlib ElementTree builds the URDF document (Element/SubElement/write/
# register_namespace); defusedxml parses untrusted input and refuses XXE /
# entity expansion (issue #6927). defusedxml does not expose the builder API,
# so building and parsing use separate imports.
import xml.etree.ElementTree as ET  # noqa: S405  # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml  # build-only; parse via DefusedET
from pathlib import Path

import defusedxml.ElementTree as DefusedET

from .._subject_anthropometrics import SubjectAnthropometrics
from ..readers.urdf_inertial import read_urdf_inertial
from ..segment_properties import SegmentProperties
from ..writers.urdf_inertial import write_urdf_inertial

UD_NS = "https://upstream-drift.dev/anthropometrics"
"""Custom XML namespace for the sidecar metadata elements."""

MODEL_KIND_METADATA_ONLY = "metadata_only"
"""The document carries per-segment inertials and metadata, no kinematics."""

MODEL_KIND_DYNAMICS = "dynamics"
"""The document declares an articulated model backed by movable joints."""

_SUPPORTED_MODEL_KINDS: frozenset[str] = frozenset(
    {MODEL_KIND_METADATA_ONLY, MODEL_KIND_DYNAMICS}
)

# URDF joint types that contribute generalized coordinates. ``fixed``
# joints are deliberately absent: they weld a child link to its parent and
# leave the assembled model with zero mobility.
_MOVABLE_JOINT_TYPES: frozenset[str] = frozenset(
    {"revolute", "continuous", "prismatic", "floating", "planar"}
)

_FLOAT_FMT = repr  # Python's shortest round-trip float repr.


# --------------------------------------------------------------------------- #
# Writer.                                                                     #
# --------------------------------------------------------------------------- #
def write_urdf_subject(anthro: SubjectAnthropometrics, output_path: Path) -> None:
    """Write *anthro* as a URDF document to *output_path*.

    The file is well-formed XML with the ``ud:`` namespace declared
    on the root ``<robot>`` element. Every ``<link>`` carries a
    ``<ud:segment>`` sidecar with the canonical metadata plus the
    standard URDF ``<inertial>`` block produced by
    :func:`write_urdf_inertial`.

    Postcondition: the document declares
    ``model_kind="metadata_only"`` and every ``<joint>`` it emits is a
    zero-origin ``fixed`` connector, so no engine can recover an
    articulated model from it — see the module docstring and
    :func:`require_dynamics_ready_urdf`.
    """
    if not isinstance(anthro, SubjectAnthropometrics):
        raise TypeError(
            f"anthro must be a SubjectAnthropometrics, got {type(anthro).__name__}"
        )
    output_path = Path(output_path)

    ET.register_namespace("ud", UD_NS)
    robot = ET.Element("robot", {"name": anthro.subject_id})

    meta_attrs = {
        "schema_version": "1",
        "model_kind": MODEL_KIND_METADATA_ONLY,
        "subject_id": anthro.subject_id,
        "height_m": _FLOAT_FMT(float(anthro.height_m)),
        "mass_kg": _FLOAT_FMT(float(anthro.mass_kg)),
        "sex": anthro.sex,
        "source_method": anthro.source_method,
    }
    if anthro.age_years is not None:
        meta_attrs["age_years"] = _FLOAT_FMT(float(anthro.age_years))
    meta_attrs["hand_length_m"] = _FLOAT_FMT(float(anthro.hand_length_m))  # type: ignore[arg-type]
    meta_attrs["hand_breadth_m"] = _FLOAT_FMT(float(anthro.hand_breadth_m))  # type: ignore[arg-type]
    ET.SubElement(robot, f"{{{UD_NS}}}metadata", meta_attrs)

    prev_seg_name: str | None = None
    for seg_name, props in anthro.segments:
        link = ET.SubElement(robot, "link", {"name": seg_name})
        seg_attrs = {
            "segment_name": props.name,
            "body_part_id": props.body_part_id,
            "length_m": _FLOAT_FMT(float(props.length_m)),
            "source_method": props.source_method,
            "source_subject_height_m": _FLOAT_FMT(float(props.source_subject_height_m)),
            "source_subject_mass_kg": _FLOAT_FMT(float(props.source_subject_mass_kg)),
        }
        if props.proximal_marker is not None:
            seg_attrs["proximal_marker"] = props.proximal_marker
        if props.distal_marker is not None:
            seg_attrs["distal_marker"] = props.distal_marker
        ET.SubElement(link, f"{{{UD_NS}}}segment", seg_attrs)
        link.append(write_urdf_inertial(props))
        if prev_seg_name is not None:
            # Connectivity stub only (issue #16314): N links need N-1 joints to
            # form a single-root URDF. The record carries no joint topology, so
            # these weld the chain rigid — hence the metadata-only label.
            joint = ET.SubElement(
                robot, "joint", {"name": f"{prev_seg_name}_{seg_name}", "type": "fixed"}
            )
            ET.SubElement(joint, "parent", {"link": prev_seg_name})
            ET.SubElement(joint, "child", {"link": seg_name})
            ET.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        prev_seg_name = seg_name

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(robot)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


# --------------------------------------------------------------------------- #
# Reader.                                                                     #
# --------------------------------------------------------------------------- #
def _read_urdf_segment(
    link: ET.Element, input_path: Path
) -> tuple[str, SegmentProperties]:
    """Build one ``(link name, SegmentProperties)`` pair from a ``<link>``."""
    seg_name = _required_attr(link, "name", "<link>")
    seg_meta = link.find(f"{{{UD_NS}}}segment")
    if seg_meta is None:
        raise ValueError(
            f"<link name={seg_name!r}> is missing required <ud:segment> "
            f"sidecar in {input_path}"
        )
    inertial = link.find("inertial")
    if inertial is None:
        raise ValueError(
            f"<link name={seg_name!r}> is missing required <inertial> in {input_path}"
        )
    try:
        props = read_urdf_inertial(
            inertial,
            name=_segment_name_attr(seg_meta, seg_name, input_path),
            body_part_id=_required_attr(seg_meta, "body_part_id", "<ud:segment>"),
            length_m=_attr_number(
                seg_meta, "length_m", "<ud:segment>", input_path, positive=True
            ),
            proximal_marker=seg_meta.get("proximal_marker"),
            distal_marker=seg_meta.get("distal_marker"),
            source_method=_required_attr(seg_meta, "source_method", "<ud:segment>"),
            source_subject_height_m=_attr_number(
                seg_meta,
                "source_subject_height_m",
                "<ud:segment>",
                input_path,
                positive=True,
            ),
            source_subject_mass_kg=_attr_number(
                seg_meta,
                "source_subject_mass_kg",
                "<ud:segment>",
                input_path,
                positive=True,
            ),
        )
    except TypeError as exc:
        raise ValueError(
            f"<link name={seg_name!r}> in {input_path} has an invalid "
            f"<ud:segment>/<inertial> value: {exc}"
        ) from exc
    return seg_name, props


def read_urdf_subject(input_path: Path) -> SubjectAnthropometrics:
    """Reverse of :func:`write_urdf_subject`.

    Recovers the metadata property sheet only. A ``model_kind`` that
    contradicts the document — ``"dynamics"`` over a chain of fixed
    joints — is rejected, because that is precisely the silent
    rigid-blob case issue #16349 guards against.
    """
    input_path = Path(input_path)
    robot = _parse_robot_root(input_path)

    meta = robot.find(f"{{{UD_NS}}}metadata")
    if meta is None:
        raise ValueError(
            f"URDF subject file is missing required <ud:metadata> in {input_path}"
        )
    _enforce_declared_model_kind(meta, input_path)

    subject_id = _required_attr(meta, "subject_id", "<ud:metadata>")
    height_m = _attr_number(
        meta, "height_m", "<ud:metadata>", input_path, positive=True
    )
    mass_kg = _attr_number(meta, "mass_kg", "<ud:metadata>", input_path, positive=True)
    sex = meta.get("sex", "unspecified")
    source_method = _required_attr(meta, "source_method", "<ud:metadata>")
    age_years = _optional_attr_number(
        meta, "age_years", "<ud:metadata>", input_path, nonnegative=True
    )
    hand_length_m = _optional_attr_number(
        meta, "hand_length_m", "<ud:metadata>", input_path, positive=True
    )
    hand_breadth_m = _optional_attr_number(
        meta, "hand_breadth_m", "<ud:metadata>", input_path, positive=True
    )

    segments: list[tuple[str, SegmentProperties]] = [
        _read_urdf_segment(link, input_path) for link in robot.findall("link")
    ]

    if not segments:
        raise ValueError(f"URDF subject file has no <link> elements in {input_path}")

    try:
        return SubjectAnthropometrics(
            subject_id=subject_id,
            height_m=height_m,
            mass_kg=mass_kg,
            segments=tuple(segments),
            source_method=source_method,
            age_years=age_years,
            sex=sex,
            hand_length_m=hand_length_m,
            hand_breadth_m=hand_breadth_m,
        )
    except TypeError as exc:
        raise ValueError(
            f"URDF subject record in {input_path} is invalid: {exc}"
        ) from exc


# --------------------------------------------------------------------------- #
# Dynamics-consumption guard (issue #16349).                                  #
# --------------------------------------------------------------------------- #
def urdf_dynamics_blockers(input_path: Path) -> tuple[str, ...]:
    """Return every reason *input_path* cannot serve as an articulated model.

    An empty tuple means the document both avoids the metadata-only
    label and carries at least one movable joint, so an engine loader
    would recover a model with mobility. Documents written without a
    ``ud:`` sidecar are judged on structure alone.
    """
    robot = _parse_robot_root(Path(input_path))
    blockers: list[str] = []

    meta = robot.find(f"{{{UD_NS}}}metadata")
    if meta is not None and meta.get("model_kind") == MODEL_KIND_METADATA_ONLY:
        blockers.append(
            f'the author declares <ud:metadata model_kind="{MODEL_KIND_METADATA_ONLY}">'
            " — inertials and segment metadata, no kinematics"
        )

    joints = robot.findall("joint")
    movable = [j for j in joints if j.get("type") in _MOVABLE_JOINT_TYPES]
    if not movable:
        blockers.append(
            f"no movable joint — {len(joints)} <joint> element(s), none of type "
            f"{sorted(_MOVABLE_JOINT_TYPES)}, so the engine welds every link to "
            "its parent and the model has zero degrees of freedom"
        )

    return tuple(blockers)


def require_dynamics_ready_urdf(input_path: Path) -> None:
    """Raise unless *input_path* describes an articulated model.

    Call this immediately before handing a URDF to a physics engine.
    A metadata-only export loads into Drake, Pinocchio and MuJoCo
    without an error and yields a rigid blob, so the check has to be
    explicit — the engines will not report it.
    """
    blockers = urdf_dynamics_blockers(input_path)
    if blockers:
        raise ValueError(
            f"{input_path} is a metadata-only URDF and must not be consumed as a "
            f"dynamics model: {'; '.join(blockers)}. Recover the record with "
            ":func:`read_urdf_subject` and build the kinematic tree from the "
            "segment definitions instead."
        )


# --------------------------------------------------------------------------- #
# Helpers.                                                                    #
# --------------------------------------------------------------------------- #
def _parse_robot_root(input_path: Path) -> ET.Element:
    """Parse *input_path* as untrusted XML and return its ``<robot>`` root."""
    root = DefusedET.parse(str(input_path)).getroot()
    if root.tag != "robot":
        raise ValueError(
            f"expected URDF root <robot>, got <{root.tag}> in {input_path}"
        )
    return root


def _enforce_declared_model_kind(meta: ET.Element, input_path: Path) -> None:
    """Validate the ``model_kind`` declaration found on ``<ud:metadata>``."""
    declared = meta.get("model_kind", MODEL_KIND_METADATA_ONLY)
    if declared not in _SUPPORTED_MODEL_KINDS:
        raise ValueError(
            f"<ud:metadata> declares unsupported model_kind {declared!r} in "
            f"{input_path} (expected one of {sorted(_SUPPORTED_MODEL_KINDS)})"
        )
    if declared == MODEL_KIND_DYNAMICS:
        # Only an honest claim may be read back as a property sheet: if the
        # document says "dynamics" while welding every link, the file is
        # wrong and the reader must not pretend otherwise.
        require_dynamics_ready_urdf(input_path)


def _required_attr(elem: ET.Element, attr: str, label: str) -> str:
    value = elem.get(attr)
    if value is None:
        raise ValueError(f"{label} is missing required attribute {attr!r}")
    return value


def _parse_attr_number(
    raw: str,
    attr: str,
    label: str,
    input_path: Path,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    try:
        number = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"{label} attribute {attr!r} must be a finite number "
            f"in {input_path}, got {raw!r}"
        ) from exc
    if (
        not math.isfinite(number)
        or (positive and number <= 0)
        or (nonnegative and number < 0)
    ):
        bound = "positive" if positive else "non-negative" if nonnegative else "finite"
        raise ValueError(
            f"{label} attribute {attr!r} must be a finite {bound} number "
            f"in {input_path}, got {raw!r}"
        )
    return number


def _attr_number(
    elem: ET.Element,
    attr: str,
    label: str,
    input_path: Path,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    return _parse_attr_number(
        _required_attr(elem, attr, label),
        attr,
        label,
        input_path,
        positive=positive,
        nonnegative=nonnegative,
    )


def _optional_attr_number(
    elem: ET.Element,
    attr: str,
    label: str,
    input_path: Path,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float | None:
    raw = elem.get(attr)
    if raw is None:
        return None
    return _parse_attr_number(
        raw, attr, label, input_path, positive=positive, nonnegative=nonnegative
    )


def _segment_name_attr(seg_meta: ET.Element, fallback: str, input_path: Path) -> str:
    """Return a present ``segment_name`` (must be non-empty) or the fallback."""
    raw = seg_meta.get("segment_name")
    if raw is None:
        return fallback
    if not raw.strip():
        raise ValueError(
            f"<ud:segment> attribute 'segment_name' must be a non-empty "
            f"string for {fallback!r} in {input_path}, got {raw!r}"
        )
    return raw
