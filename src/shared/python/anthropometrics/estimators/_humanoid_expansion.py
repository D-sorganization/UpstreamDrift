"""Expand coarse published ratio tables to the humanoid segment graph.

Dempster (1955) and Zatsiorsky & Seluyanov (1985) tabulate eight segment
classes (head, trunk, upper_arm, forearm, hand, thigh, shank, foot). The
UpstreamDrift humanoid uses 21 anatomical names (``_SEGMENT_NAME_MAP`` in
``humanoid_character_builder.core.anthropometry``). Assigning every trunk
partition and virtual joint the *entire* trunk/limb class mass and then
renormalising inflated totals (#15014).

This module expands a coarse class table into per-class rows that close to
unit body mass without renormalisation:

* **Limbs** — left/right anatomical names share the published bilateral row
  mass (e.g. Dempster thigh 10 % per side).
* **Trunk interior** — when the coarse table publishes thorax, lumbar and
  pelvis masses that sum to the trunk class (Winter 2009 Table 4.1 for
  Dempster; abdomen stored as lumbar), those masses are used. Otherwise the
  trunk fraction splits by stature-length shares from model geometry
  (Drillis & Contini 1966; Winter 2009; same proportions as ``_GEOMETRY``).
* **Virtual joints** — neck, shoulder and hip masses follow
  ``VIRTUAL_SEGMENTS`` (de Leva humanoid convention, #13010).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from src.shared.python.body_segment_parameters.de_leva_1996 import (
    SegmentRow,
    table4_row,
)

from ._base import SegmentRatios
from ._json_loader import _TRUNK_PART_IDS
from ._local_anthropometry import load_local_anthropometry_module

if TYPE_CHECKING:
    from collections.abc import Mapping

_ANTHROPOMETRY_MODULE = load_local_anthropometry_module(__name__)
VIRTUAL_SEGMENTS = _ANTHROPOMETRY_MODULE.VIRTUAL_SEGMENTS
_GEOMETRY = _ANTHROPOMETRY_MODULE._GEOMETRY
_SEGMENT_NAME_MAP = _ANTHROPOMETRY_MODULE._SEGMENT_NAME_MAP
_VIRTUAL_INERTIA = _ANTHROPOMETRY_MODULE._VIRTUAL_INERTIA
virtual_segment_count = _ANTHROPOMETRY_MODULE.virtual_segment_count


_COARSE_CLASS_IDS = frozenset(
    {
        "head",
        "trunk",
        "upper_arm",
        "forearm",
        "hand",
        "thigh",
        "shank",
        "foot",
    }
)


#: Trunk partition uses male model geometry; both coarse tables are sex-agnostic.
_GEOM = _GEOMETRY["male"]

#: de Leva (1996) Table 4 rows for the interior trunk parts, superior first.
#: Neither Dempster (1955) nor the eight-class Zatsiorsky table publishes part
#: radii or part centres of mass, so the parts borrow these rows; every coarse
#: table declares the borrowing under ``trunk_part_inertia_source`` (#17074).
TRUNK_PART_ROWS: dict[str, str] = {
    "thorax": "upt_cerv_xyph",
    "lumbar": "mpt_xyph_omph",
    "pelvis": "lpt_omph_midh",
}

#: Sex of the borrowed part rows; the coarse tables carry no sex of their own.
_TRUNK_PART_SEX = "male"

#: Interior trunk length sum (neck mass is carved from head, not trunk).
_TRUNK_LENGTH_SUM = _GEOM["thorax"][0] + _GEOM["lumbar"][0] + _GEOM["pelvis"][0]


def _virtual_mass_total(virtual_key: str) -> float:
    """Return total body-mass fraction for a bilateral virtual segment class."""
    parent, share = VIRTUAL_SEGMENTS[virtual_key]
    _ = parent
    return share * virtual_segment_count(virtual_key)


_TRUNK_PART_SUM_TOL = 1e-6


def _trunk_piece_mass(trunk_mass_ratio: float, piece: str) -> float:
    """Allocate a fraction of published trunk mass to thorax/lumbar/pelvis."""
    length_share = _GEOM[piece][0] / _TRUNK_LENGTH_SUM
    return trunk_mass_ratio * length_share


def _require_positive_mass_ratio(name: str, value: float) -> float:
    """Return *value* when it is a finite body-mass fraction above zero."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"{name} mass ratio must be finite and positive, got {value!r}"
        )
    return value


def _published_trunk_part_masses(
    coarse_classes: Mapping[str, SegmentRatios],
) -> tuple[float, float, float] | None:
    """Return published thorax/lumbar/pelvis masses when the table defines them.

    Preconditions: a partial partition is rejected. When all three parts are
    present, each mass is finite and positive and the three sum to the trunk
    class mass.
    """
    present = [key for key in _TRUNK_PART_IDS if key in coarse_classes]
    if not present:
        return None
    missing = [key for key in _TRUNK_PART_IDS if key not in coarse_classes]
    if missing:
        raise ValueError(
            "coarse trunk partition requires thorax, lumbar, and pelvis "
            f"together; missing {missing}"
        )
    thorax_mass = _require_positive_mass_ratio(
        "thorax", coarse_classes["thorax"].mass_ratio
    )
    lumbar_mass = _require_positive_mass_ratio(
        "lumbar", coarse_classes["lumbar"].mass_ratio
    )
    pelvis_mass = _require_positive_mass_ratio(
        "pelvis", coarse_classes["pelvis"].mass_ratio
    )
    part_sum = thorax_mass + lumbar_mass + pelvis_mass
    trunk_mass = _require_positive_mass_ratio(
        "trunk", coarse_classes["trunk"].mass_ratio
    )
    if abs(part_sum - trunk_mass) > _TRUNK_PART_SUM_TOL:
        raise ValueError(
            "thorax, lumbar, and pelvis mass ratios must sum to the trunk "
            f"mass ratio {trunk_mass!r}, got {part_sum!r}"
        )
    return thorax_mass, lumbar_mass, pelvis_mass


def _virtual_ratios(virtual_key: str) -> SegmentRatios:
    """Build ratio row for a model-only virtual segment."""
    length, _width, _depth = _GEOM[virtual_key]
    com, sagittal, transverse, longitudinal = _VIRTUAL_INERTIA[virtual_key]
    parent, share = VIRTUAL_SEGMENTS[virtual_key]
    _ = parent
    return SegmentRatios(
        mass_ratio=share,
        length_ratio=length,
        com_proximal_ratio=com,
        gyration_sagittal=sagittal,
        gyration_transverse=transverse,
        gyration_longitudinal=longitudinal,
    )


def _scaled_ratios(
    template: SegmentRatios,
    *,
    mass_ratio: float,
    length_ratio: float,
) -> SegmentRatios:
    """Copy published radii/CoM onto a derived mass and length."""
    return SegmentRatios(
        mass_ratio=mass_ratio,
        length_ratio=length_ratio,
        com_proximal_ratio=template.com_proximal_ratio,
        gyration_sagittal=template.gyration_sagittal,
        gyration_transverse=template.gyration_transverse,
        gyration_longitudinal=template.gyration_longitudinal,
    )


def _trunk_part_ratios(piece: str, mass_ratio: float) -> SegmentRatios:
    """Build one interior trunk part from its de Leva Table 4 part row.

    A centre-of-mass fraction and a gyration fraction are fractions of the
    length the row was printed with, so the part keeps the printed distance in
    metres: ``k_part = k_row * L_row / L_part`` and likewise for the centre of
    mass. Copying the whole-trunk fractions onto part lengths of 0.170, 0.108
    and 0.078 stature shrank the trunk's axial inertia to 15 % of the
    published whole-trunk value and put the hand's centre of mass 8 cm too
    distal (#17074, UD-K-01).
    """
    length_ratio = _GEOM[piece][0]
    row: SegmentRow = table4_row(TRUNK_PART_ROWS[piece], _TRUNK_PART_SEX)
    scale = row.length_ratio / length_ratio
    return SegmentRatios(
        mass_ratio=mass_ratio,
        length_ratio=length_ratio,
        com_proximal_ratio=row.com_fraction * scale,
        gyration_sagittal=row.radii[0] * scale,
        gyration_transverse=row.radii[1] * scale,
        gyration_longitudinal=row.radii[2] * scale,
    )


def is_coarse_published_table(
    segment_classes: Mapping[str, SegmentRatios],
) -> bool:
    """Return True when *segment_classes* is an eight-class Dempster/Zatsiorsky table."""
    return _COARSE_CLASS_IDS.issubset(segment_classes.keys())


def _partition_trunk_masses(
    coarse_classes: Mapping[str, SegmentRatios],
) -> tuple[float, float, float]:
    """Return thorax/lumbar/pelvis masses after virtual shoulder and hip carve.

    Published part masses win when the table supplies them. Otherwise the
    trunk class is split by model-geometry length. Postcondition: each
    returned mass is positive, and the parts plus carved shoulder and hip
    mass equal the trunk class mass.
    """
    published = _published_trunk_part_masses(coarse_classes)
    if published is None:
        trunk = coarse_classes["trunk"]
        thorax_mass = _trunk_piece_mass(trunk.mass_ratio, "thorax")
        lumbar_mass = _trunk_piece_mass(trunk.mass_ratio, "lumbar")
        pelvis_mass = _trunk_piece_mass(trunk.mass_ratio, "pelvis")
    else:
        thorax_mass, lumbar_mass, pelvis_mass = published
    shoulder_mass = _virtual_mass_total("shoulder")
    hip_mass = _virtual_mass_total("hip")
    thorax_mass -= shoulder_mass
    pelvis_mass -= hip_mass
    if thorax_mass <= 0 or lumbar_mass <= 0 or pelvis_mass <= 0:
        raise ValueError(
            "trunk partition masses must stay positive after virtual carve"
        )
    return thorax_mass, lumbar_mass, pelvis_mass


def _limb_class_ratios(
    coarse_classes: Mapping[str, SegmentRatios],
) -> dict[str, SegmentRatios]:
    """Map published limb classes onto humanoid geometry length ratios."""
    mapping = (
        ("upper_arm", "upper_arm"),
        ("forearm", "forearm"),
        ("hand", "hand"),
        ("thigh", "thigh"),
        ("shin", "shank"),
        ("foot", "foot"),
    )
    return {
        humanoid_key: _scaled_ratios(
            coarse_classes[coarse_key],
            mass_ratio=coarse_classes[coarse_key].mass_ratio,
            length_ratio=_GEOM[humanoid_key][0],
        )
        for humanoid_key, coarse_key in mapping
    }


def resolve_humanoid_segment_table(
    segment_classes: Mapping[str, SegmentRatios],
    segment_name_map: Mapping[str, str],
) -> tuple[dict[str, SegmentRatios], dict[str, str], bool]:
    """Expand published coarse tables; pass custom tables through unchanged.

    Returns
    -------
    segment_classes, segment_name_map, normalize_mass
    """
    if is_coarse_published_table(segment_classes):
        expanded, name_map = expand_coarse_table_to_humanoid(segment_classes)
        return expanded, name_map, False
    return dict(segment_classes), dict(segment_name_map), True


def expand_coarse_table_to_humanoid(
    coarse_classes: Mapping[str, SegmentRatios],
) -> tuple[dict[str, SegmentRatios], dict[str, str]]:
    """Return ``(segment_classes, segment_name_map)`` for :func:`_base.build_subject_from_ratio_table`.

    Parameters
    ----------
    coarse_classes
        Published eight-class table keyed by Dempster / Zatsiorsky class id.

    Raises
    ------
    ValueError
        If required coarse keys are missing.
    """
    required = (
        "head",
        "trunk",
        "upper_arm",
        "forearm",
        "hand",
        "thigh",
        "shank",
        "foot",
    )
    missing = [key for key in required if key not in coarse_classes]
    if missing:
        raise ValueError(f"coarse table missing classes: {missing}")

    head = coarse_classes["head"]

    neck_mass = VIRTUAL_SEGMENTS["neck"][1]
    head_mass = head.mass_ratio - neck_mass
    if head_mass <= 0:
        raise ValueError("head mass after neck carve must stay positive")

    thorax_mass, lumbar_mass, pelvis_mass = _partition_trunk_masses(coarse_classes)

    expanded: dict[str, SegmentRatios] = {
        "head": _scaled_ratios(
            head,
            mass_ratio=head_mass,
            length_ratio=_GEOM["head"][0],
        ),
        "neck": _virtual_ratios("neck"),
        "thorax": _trunk_part_ratios("thorax", thorax_mass),
        "lumbar": _trunk_part_ratios("lumbar", lumbar_mass),
        "pelvis": _trunk_part_ratios("pelvis", pelvis_mass),
        "shoulder": _virtual_ratios("shoulder"),
        "hip": _virtual_ratios("hip"),
    }
    expanded.update(_limb_class_ratios(coarse_classes))

    return expanded, dict(_SEGMENT_NAME_MAP)
