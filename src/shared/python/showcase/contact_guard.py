"""Contact-run MJCF guard and club-head geometry report (#16547).

A contact run whose model has no active collision mask silently simulates no
contact at all: every geom is visual-only (``contype=0``) and MuJoCo's stock
collision filter has nothing to pair. The guard accepts a model that keeps a
nonzero ``contype`` on at least one geom, declares explicit ``<pair>`` contacts
(not filtered by ``contype``), or disables stock contact on purpose for a
custom contact law (``<flag contact="disable"/>``).

The geometry report measures a club-head MJCF read-only: enclosed visual
volume, convex-hull collision volume and how far the visual shell protrudes
past the hull. ``assets/club_heads/driver-head-460cc.xml`` is never modified
(UD#16387 hold), and the include-tree guard of :mod:`mjcf_guard` still rejects
it as an include plus any procedural capsule hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
from xml.etree.ElementTree import Element  # type-only; all parsing is defused

import defusedxml.ElementTree as ET
import numpy as np
from defusedxml.common import DefusedXmlException
from numpy.typing import NDArray

from src.shared.python.showcase.mjcf_guard import resolve_include_tree

Array = NDArray[np.float64]

_STL_RECORD = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
_STL_HEADER_BYTES = 84
_DEFAULT_CONTYPE = "1"
_PLANE_EPS = 1e-12


class ContactModelError(RuntimeError):
    """A contact run would simulate with no collidable geometry."""


@dataclass(frozen=True)
class ClubHeadGeometry:
    """Measured collision geometry of a club-head MJCF (metres, cubic metres)."""

    visual_volume_m3: float
    collision_volume_m3: float
    max_protrusion_m: float


def _parse(path: Path) -> Element:
    try:
        return ET.parse(path).getroot()
    except (ET.ParseError, DefusedXmlException) as exc:
        raise ContactModelError(f"unparseable MJCF {path}: {exc}") from exc


def _fromstring(text: str) -> Element:
    try:
        return ET.fromstring(text)
    except (ET.ParseError, DefusedXmlException) as exc:
        raise ContactModelError(f"unparseable MJCF text: {exc}") from exc


def _default_geom_attrs(root: Element) -> dict[str, dict[str, str]]:
    """Effective ``<geom>`` attributes of every default class, by class name."""
    attrs: dict[str, dict[str, str]] = {"main": {}}

    def visit(default: Element, inherited: dict[str, str]) -> None:
        merged = dict(inherited)
        for geom in default.findall("geom"):
            merged.update(geom.attrib)
        attrs[default.get("class") or "main"] = merged
        for child in default.findall("default"):
            visit(child, merged)

    for default in root.findall("default"):
        visit(default, {})
    return attrs


def _effective(
    geom: Element,
    defaults: dict[str, dict[str, str]],
    name: str,
    fallback: str,
) -> str:
    """Geom attribute ``name``: explicit, else its default class, else ``fallback``."""
    value = geom.get(name)
    if value is not None:
        return value
    return defaults.get(geom.get("class") or "main", {}).get(name, fallback)


def _contype(geom: Element, defaults: dict[str, dict[str, str]], source: str) -> int:
    try:
        return int(_effective(geom, defaults, "contype", _DEFAULT_CONTYPE))
    except ValueError as exc:
        raise ContactModelError(
            f"{source}: non-integer contype on geom {geom.get('name')!r}"
        ) from exc


def _only_visual(roots: tuple[Element, ...], source: str) -> str | None:
    """Comma-joined geom labels when no geom can collide, else ``None``."""
    if any(
        flag.get("contact") == "disable" for root in roots for flag in root.iter("flag")
    ):
        return None
    if any(next(root.iter("pair"), None) is not None for root in roots):
        return None
    defaults: dict[str, dict[str, str]] = {}
    for root in roots:
        defaults.update(_default_geom_attrs(root))
    names: list[str] = []
    total = 0
    for root in roots:
        for geom in root.iter("geom"):
            total += 1
            if _contype(geom, defaults, source) == 0:
                names.append(geom.get("name") or "unnamed geom")
    if not total or len(names) < total:
        return None
    return ", ".join(names)


def require_contact_geometry(
    model: Element | str | Path, *, source: str | None = None
) -> None:
    """Raise unless a contact run of ``model`` can generate contact.

    ``model`` is a parsed element, MJCF text, or a file path. A file is
    resolved through its include tree first, so the held driver head and the
    capsule-hand hold of #16466 still apply. Accepted models keep a nonzero
    ``contype`` on at least one geom, declare explicit ``<pair>`` contacts, or
    disable stock contact for a custom law.
    """
    if isinstance(model, Path):
        roots = tuple(_parse(path) for path in resolve_include_tree(model))
        label = source or model.name
    elif isinstance(model, str):
        roots = (_fromstring(model),)
        label = source or "MJCF text"
    elif isinstance(model, Element):
        roots = (model,)
        label = source or "MJCF"
    else:
        raise TypeError(f"model must be Element, str or Path, not {type(model)}")
    visual = _only_visual(roots, label)
    if visual is not None:
        raise ContactModelError(
            f"{label}: no geom can collide (all contype=0): {visual}"
        )


def _read_stl(path: Path) -> Array:
    """``(n, 3, 3)`` triangles of a binary STL, in the file's own units."""
    raw = path.read_bytes()
    if len(raw) < _STL_HEADER_BYTES:
        raise ContactModelError(f"{path} is not a binary STL")
    count = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
    if len(raw) != _STL_HEADER_BYTES + count * _STL_RECORD.itemsize:
        raise ContactModelError(f"{path} is not a binary STL of {count} triangles")
    data = np.frombuffer(raw, dtype=_STL_RECORD, count=count, offset=_STL_HEADER_BYTES)
    return np.asarray(data["v"], dtype=float)


def _soup_volume(triangles: Array) -> float:
    """Enclosed volume of a triangle soup: the scalar triple product sum."""
    cross = np.cross(triangles[:, 1], triangles[:, 2])
    return float(np.einsum("ij,ij->i", triangles[:, 0], cross).sum() / 6.0)


def _mesh_files(root: Element, xml_file: Path) -> dict[str, Path]:
    """Mesh asset name to STL path, honouring ``<compiler meshdir>``."""
    meshdir = "."
    for compiler in root.iter("compiler"):
        meshdir = compiler.get("meshdir") or meshdir
    files: dict[str, Path] = {}
    for mesh in root.iter("mesh"):
        name, file = mesh.get("name"), mesh.get("file")
        if name and file:
            files[name] = xml_file.parent / meshdir / file
    return files


def _split_meshes(root: Element, source: str) -> tuple[list[str], list[str]]:
    """Mesh asset names used by visual (``contype=0``) and collision geoms."""
    defaults = _default_geom_attrs(root)
    visual: list[str] = []
    collision: list[str] = []
    for geom in root.iter("geom"):
        mesh = geom.get("mesh")
        if mesh is not None:
            target = visual if _contype(geom, defaults, source) == 0 else collision
            target.append(mesh)
    return visual, collision


def _triangles(names: list[str], files: dict[str, Path], source: str) -> Array:
    missing = [name for name in names if name not in files]
    if missing:
        raise ContactModelError(
            f"{source}: mesh geoms without an asset file: {missing}"
        )
    return np.concatenate([_read_stl(files[name]) for name in names])


def _max_protrusion(visual: Array, hull: Array) -> float:
    """Farthest visual vertex outside the convex hull's face planes."""
    normal = np.cross(hull[:, 1] - hull[:, 0], hull[:, 2] - hull[:, 0])
    length = np.linalg.norm(normal, axis=1)
    keep = length > _PLANE_EPS
    planes = normal[keep] / length[keep, None]
    origins = hull[keep, 0]
    points = np.unique(visual.reshape(-1, 3), axis=0)
    offset = points[:, None, :] - origins[None, :, :]
    return max(0.0, float(np.einsum("pfk,fk->pf", offset, planes).max()))


def report_club_head_geometry(xml_file: Path) -> ClubHeadGeometry:
    """Measure visual volume, hull volume and visual-to-hull protrusion.

    Reads ``xml_file`` and the binary STLs it references; nothing is written,
    so the held driver head stays byte-identical (UD#16387). Lengths are in the
    STL's units (metres for the committed driver assets).
    """
    root = _parse(xml_file)
    source = xml_file.name
    files = _mesh_files(root, xml_file)
    visual_names, collision_names = _split_meshes(root, source)
    if not visual_names or not collision_names:
        raise ContactModelError(f"{source}: needs visual and collision mesh geoms")
    visual = _triangles(visual_names, files, source)
    hull = _triangles(collision_names, files, source)
    return ClubHeadGeometry(
        visual_volume_m3=_soup_volume(visual),
        collision_volume_m3=_soup_volume(hull),
        max_protrusion_m=_max_protrusion(visual, hull),
    )
