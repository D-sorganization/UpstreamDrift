"""JSON ratio-table loader for the file-backed estimators.

The JSON schema (shared by :file:`ratios/dempster_1955.json` and
:file:`ratios/zatsiorsky_seluyanov_1985.json`) is::

    {
      "method": "<method_name>",
      "citation": "<bibliographic citation>",
      "segments": {
        "<class_id>": {
          "mass_ratio": <float>,
          "length_ratio": <float>,
          "com_proximal_ratio": <float>,
          "gyration_radii": {
            "sagittal": <float>,
            "transverse": <float>,
            "longitudinal": <float>
          }
        },
        "<another_class_id>": "<same segment object>"
      },
      "segment_name_map": {
        "<anatomical_name>": "<class_id>",
        "<another_anatomical_name>": "<class_id>"
      },
      "table_kind": "coarse_eight_class"  # optional; Dempster / Zatsiorsky
    }

Coarse eight-class tables (:attr:`COARSE_TABLE_KIND`) ship the published
Dempster (1955) or Zatsiorsky-Seluyanov (1985) segment classes. Optional
thorax, lumbar, and pelvis rows may store ``mass_ratio`` only; length and
inertia are copied from the trunk row. The legacy ``segment_name_map`` that
duplicated trunk mass across partitions is **not** used;
:mod:`_humanoid_expansion` replaces it at estimate time (#15014).

This module parses that schema into the same in-memory
representation (:class:`SegmentRatios` + a flat name map) used by
the de Leva wrapper, so all three estimators run through one
shared driver in :mod:`_base`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._base import SegmentRatios

COARSE_TABLE_KIND = "coarse_eight_class"

#: Coarse tables borrow interior trunk-part inertia; the key names the source.
TRUNK_PART_INERTIA_SOURCE_KEY = "trunk_part_inertia_source"

#: A row's declared published length restates the length its fractions belong
#: to; a mismatch means fractions from one row were pasted onto another's length.
_PUBLISHED_LENGTH_TOL = 1.0e-3


@dataclass(frozen=True)
class LoadedRatioTable:
    """Parsed ratio-table JSON file."""

    method_name: str
    citation: str
    segment_classes: dict[str, SegmentRatios]
    segment_name_map: dict[str, str]


def _require_keys(obj: dict[str, Any], keys: tuple[str, ...], context: str) -> None:
    """Raise ``ValueError`` if any *keys* are missing from *obj*."""
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"{context} is missing required keys: {sorted(missing)}")


_TRUNK_PART_IDS = ("thorax", "lumbar", "pelvis")


def _segment_raw(
    class_id: str,
    raw: dict[str, Any],
    trunk_raw: dict[str, Any] | None,
) -> dict[str, Any]:
    """Fill length and inertia on a mass-only trunk part from the trunk row.

    Preconditions: *raw* is a mapping. A trunk part that omits ``length_ratio``
    must have a trunk template. Mass on the part row replaces the template mass.
    """
    if not isinstance(raw, dict):
        raise ValueError(
            f"segment {class_id!r} must be a mapping, got {type(raw).__name__}"
        )
    if "length_ratio" in raw or class_id not in _TRUNK_PART_IDS:
        return raw
    if trunk_raw is None:
        raise ValueError(
            f"segment {class_id!r} stores mass only and requires a trunk row "
            "to supply length and inertia"
        )
    merged = dict(trunk_raw)
    merged.update(raw)
    return merged


def _validate_coarse_row(class_id: str, raw: dict[str, Any]) -> None:
    """Enforce the sourced bounds and declared published length of one row.

    A row that carries ``gyration_radii`` states, in ``endpoints``, which
    landmark pair its fractions were published against and, in
    ``published_length_ratio``, that pair's length. Every quantity is a
    fraction of a segment length, so each lies in ``(0, 1]``. A row whose
    declared published length disagrees with the length it is applied to has
    had one paper's fractions pasted onto another paper's length (#17074).
    """
    if "gyration_radii" not in raw:
        return
    context = f"segment {class_id!r}"
    _require_keys(raw, ("endpoints", "published_length_ratio"), context)
    endpoints = raw["endpoints"]
    if not isinstance(endpoints, str) or not endpoints.strip():
        raise ValueError(f"{context} endpoints must name a landmark pair")
    published = raw["published_length_ratio"]
    if not isinstance(published, (int, float)) or not 0 < float(published) <= 1:
        raise ValueError(f"{context} published_length_ratio must be in (0, 1]")
    if abs(float(published) - float(raw["length_ratio"])) > _PUBLISHED_LENGTH_TOL:
        raise ValueError(
            f"{context} declares published length {published!r} for "
            f"{endpoints!r} but applies its fractions to "
            f"{raw['length_ratio']!r}; fractions belong to the length they "
            "were published with"
        )
    for key in ("mass_ratio", "length_ratio"):
        value = raw[key]
        if not isinstance(value, (int, float)) or not 0 < float(value) <= 1:
            raise ValueError(f"{context} {key} must be in (0, 1], got {value!r}")
    com = raw["com_proximal_ratio"]
    if not isinstance(com, (int, float)) or not 0 < float(com) < 1:
        raise ValueError(
            f"{context} com_proximal_ratio must be in (0, 1), got {com!r}"
        )
    for axis, value in raw["gyration_radii"].items():
        if not isinstance(value, (int, float)) or not 0 < float(value) <= 1:
            raise ValueError(
                f"{context} {axis} gyration fraction must be in (0, 1], "
                f"got {value!r}"
            )


def _parse_segment_ratios(class_id: str, raw: dict[str, Any]) -> SegmentRatios:
    """Convert a single segments-table entry into a :class:`SegmentRatios`."""
    _require_keys(
        raw,
        ("mass_ratio", "length_ratio", "com_proximal_ratio", "gyration_radii"),
        f"segment {class_id!r}",
    )
    gyr = raw["gyration_radii"]
    if not isinstance(gyr, dict):
        raise ValueError(
            f"segment {class_id!r} gyration_radii must be a mapping, "
            f"got {type(gyr).__name__}"
        )
    _require_keys(
        gyr,
        ("sagittal", "transverse", "longitudinal"),
        f"segment {class_id!r} gyration_radii",
    )
    return SegmentRatios(
        mass_ratio=float(raw["mass_ratio"]),
        length_ratio=float(raw["length_ratio"]),
        com_proximal_ratio=float(raw["com_proximal_ratio"]),
        gyration_sagittal=float(gyr["sagittal"]),
        gyration_transverse=float(gyr["transverse"]),
        gyration_longitudinal=float(gyr["longitudinal"]),
    )


def load_ratio_table(path: Path) -> LoadedRatioTable:
    """Parse a ratio-table JSON file into a :class:`LoadedRatioTable`.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the JSON is structurally invalid (missing keys, wrong
        types, empty tables, name-map references to unknown
        classes).
    """
    if not path.exists():
        raise FileNotFoundError(f"ratio table file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        raise ValueError(
            f"ratio table {path!s} root must be an object, got {type(data).__name__}"
        )
    table_kind = str(data.get("table_kind", ""))
    coarse_table = table_kind == COARSE_TABLE_KIND
    required_keys: tuple[str, ...] = ("method", "citation", "segments")
    if not coarse_table:
        required_keys = (*required_keys, "segment_name_map")
    _require_keys(data, required_keys, f"ratio table {path!s}")
    raw_segments = data["segments"]
    raw_name_map = data.get("segment_name_map", {})
    if not isinstance(raw_segments, dict) or not raw_segments:
        raise ValueError(f"ratio table {path!s} 'segments' must be a non-empty mapping")
    if not coarse_table:
        if not isinstance(raw_name_map, dict) or not raw_name_map:
            raise ValueError(
                f"ratio table {path!s} 'segment_name_map' must be a non-empty mapping"
            )
    elif raw_name_map:
        raise ValueError(
            f"ratio table {path!s} sets table_kind={COARSE_TABLE_KIND!r}; "
            "omit segment_name_map (humanoid expansion supplies the map)"
        )

    trunk_raw = raw_segments.get("trunk")
    if not isinstance(trunk_raw, dict):
        trunk_raw = None
    if coarse_table:
        source = data.get(TRUNK_PART_INERTIA_SOURCE_KEY)
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"ratio table {path!s} sets table_kind={COARSE_TABLE_KIND!r}; "
                f"declare {TRUNK_PART_INERTIA_SOURCE_KEY!r} because the "
                "interior trunk-part inertia is borrowed, not published"
            )
        for class_id, raw in raw_segments.items():
            if isinstance(raw, dict):
                _validate_coarse_row(class_id, raw)
    classes = {
        class_id: _parse_segment_ratios(
            class_id,
            _segment_raw(class_id, raw, trunk_raw),
        )
        for class_id, raw in raw_segments.items()
    }
    name_map = {str(k): str(v) for k, v in raw_name_map.items()}

    unknown = sorted({c for c in name_map.values() if c not in classes})
    if unknown:
        raise ValueError(
            f"ratio table {path!s} segment_name_map references unknown "
            f"classes: {unknown}"
        )

    return LoadedRatioTable(
        method_name=str(data["method"]),
        citation=str(data["citation"]),
        segment_classes=classes,
        segment_name_map=name_map,
    )
