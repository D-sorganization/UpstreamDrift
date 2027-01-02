"""Scene contract of the 3D model viewer: one ``.npz`` file of SI arrays (#18233).

World frame, z up. ``T`` samples, ``B`` bodies, ``P`` points, ``L`` links, ``E``
events, ``S`` segments, ``V`` load vectors, ``N`` skin vertices, ``F`` faces, ``K``
bodies per vertex. Quaternions are w, x, y, z and turn body axes into world axes.
Positions and lengths are in metres, times in seconds, masses in kilograms and
inertia in kg m². ``load_value`` is in newtons where ``load_kind`` is ``force``
and in newton-metres where it is ``moment``.
``closure_deg_s`` holds the named rate-of-closure series; NaN is a gap.
The viewer shows what the file holds; it does not fit, filter or solve anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeAlias
import zipfile
import zlib

import numpy as np

from src.shared.python.body_part_viz.inertia_geometry import inertia_ellipsoid

Scene: TypeAlias = dict[str, np.ndarray]
Shape: TypeAlias = tuple[str | int, ...]

#: Always present. ``target_direction`` is horizontal, from the ball to the target.
CORE: dict[str, Shape] = {
    "t": ("T",),
    "body_names": ("B",),
    "body_pos_m": ("T", "B", 3),
    "body_quat_wxyz": ("T", "B", 4),
    "point_names": ("P",),
    "point_pos_m": ("T", "P", 3),
    "skeleton_links": ("L", 2),
    "event_names": ("E",),
    "event_time_s": ("E",),
    "target_direction": (3,),
    "handedness": (),
}
#: Each layer is given whole or left out. Centre of mass and inertia are in the
#: body frame. ``load_at_m`` is where a vector acts; a NaN ``load_value`` is a gap.
LAYERS: dict[str, dict[str, Shape]] = {
    "skin": {
        "skin_vertices_m": ("N", 3),
        "skin_faces": ("F", 3),
        "skin_body": ("N", "K"),
        "skin_weight": ("N", "K"),
        "skin_bind_pos_m": ("B", 3),
        "skin_bind_quat_wxyz": ("B", 4),
    },
    "segments": {
        "segment_body": ("S",),
        "segment_com_m": ("S", 3),
        "segment_mass_kg": ("S",),
        "segment_inertia_kg_m2": ("S", 3, 3),
    },
    "closure": {
        "closure_names": ("C",),
        "closure_deg_s": ("T", "C"),
    },
    "loads": {
        "load_names": ("V",),
        "load_kind": ("V",),
        "load_case": ("V",),
        "load_at_m": ("T", "V", 3),
        "load_value": ("T", "V", 3),
    },
}
_TEXT = {"body_names", "point_names", "event_names", "handedness"} | {
    "closure_names",
    "load_names",
    "load_kind",
    "load_case",
}
#: Index field -> the size its values must stay below.
_INDEX = {
    "skeleton_links": "P",
    "skin_faces": "N",
    "skin_body": "B",
    "segment_body": "B",
}
_UNIT_TOLERANCE = 1e-3
#: Sizes that must not be zero when their fields are given.
_NOT_EMPTY = frozenset("BPSVNFKC")
_UNIQUE = ("body_names", "point_names", "event_names")


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _array(name: str, value: Any) -> np.ndarray:
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} is not an array: {error}") from error


def _typed(name: str, array: np.ndarray, sizes: Mapping[str | int, int]) -> np.ndarray:
    if name in _TEXT:
        _require(array.dtype.kind == "U", f"{name} must hold text")
        return array.copy()
    if name in _INDEX:
        _require(array.dtype.kind in "iu", f"{name} must hold whole numbers")
        size = sizes[_INDEX[name]]
        _require(((array >= 0) & (array < size)).all(), f"{name} is out of range")
        return array.astype(np.int64)
    _require(array.dtype.kind in "fiu", f"{name} must hold real numbers")
    if name == "load_value":
        values = array.astype(np.float64)
        gaps = np.isnan(values)
        _require(
            not np.isinf(values).any()
            and ((gaps.all(axis=-1)) | (~gaps.any(axis=-1))).all(),
            "load_value contains non-finite values or partial gaps",
        )
        return values
    if name == "closure_deg_s":  # NaN is a gap
        _require(not np.isinf(array).any(), f"{name} contains non-finite values")
        return array.astype(np.float64)
    _require(not (~np.isfinite(array)).any(), f"{name} contains non-finite values")
    return array.astype(np.float64)


def _fields(given: Mapping[str, Any]) -> dict[str, Shape]:
    bad = [key for key in given if not isinstance(key, str)]
    _require(not bad, f"scene field names must be text, got {bad!r}")
    fields = dict(CORE)
    for layer, names in LAYERS.items():
        present = [name for name in names if name in given]
        if present:
            missing = sorted(set(names) - set(present))
            _require(not missing, f"the {layer} layer lacks {', '.join(missing)}")
            fields.update(names)
    missing = [name for name in CORE if name not in given]
    _require(not missing, f"the scene lacks {', '.join(missing)}")
    unknown = sorted(set(given) - set(fields))
    _require(not unknown, f"unknown scene fields: {', '.join(unknown)}")
    return fields


def validate_scene(given: Mapping[str, Any]) -> Scene:
    """Return a checked copy of ``given``.

    Postcondition: declared shapes and types, increasing time, unit quaternions,
    skin weights that sum to one, a face with area at every skinned vertex that
    a face uses, and segments some real body could have. There is at least one
    body and point, a given layer is not empty, and no body name, point name,
    event name, skeleton link or load repeats. A NaN ``load_value`` is a gap
    only as a whole vector; a partial NaN is refused.

    Raises:
        ValueError: Naming the field that breaks the contract.
    """
    sizes: dict[str | int, int] = {}
    scene: Scene = {}
    for name, spec in _fields(given).items():
        array = _array(name, given[name])
        fits = array.ndim == len(spec) and all(
            size == (dim if isinstance(dim, int) else sizes.setdefault(dim, size))
            for dim, size in zip(spec, array.shape, strict=True)
        )
        _require(fits, f"{name} has shape {array.shape}, expected {spec}")
        empty = any(sizes.get(dim) == 0 for dim in spec if dim in _NOT_EMPTY)
        _require(not empty, f"{name} is empty")
        scene[name] = _typed(name, array, sizes)
    for name in _UNIQUE:
        _require(
            len(set(scene[name].tolist())) == scene[name].size,
            f"{name} must not repeat",
        )
    links = scene["skeleton_links"]
    _require(
        (links[:, 0] != links[:, 1]).all(),
        "skeleton_links must join two different points",
    )
    ordered = np.sort(links, axis=1)
    _require(
        len({tuple(row) for row in ordered.tolist()}) == len(ordered),
        "skeleton_links must not repeat",
    )
    if "skin_body" in scene:
        bodies, weights = scene["skin_body"], scene["skin_weight"]
        repeated = any(
            len({b for b, w in zip(row, wrow, strict=True) if w > 0})
            < sum(1 for w in wrow if w > 0)
            for row, wrow in zip(bodies.tolist(), weights.tolist(), strict=True)
        )
        _require(
            not repeated, "skin_body must not repeat a weighted body within a vertex"
        )
    time, target = scene["t"], scene["target_direction"]
    _require(time.size >= 2 and (np.diff(time) > 0).all(), "t must increase")
    events = scene["event_time_s"]
    _require(
        ((events >= time[0]) & (events <= time[-1])).all(),
        "event_time_s must lie within t",
    )
    _require(
        abs(np.linalg.norm(target) - 1) < _UNIT_TOLERANCE
        and abs(target[2]) < _UNIT_TOLERANCE,
        "target_direction must be a horizontal unit vector",
    )
    _require(str(scene["handedness"]) in ("left", "right"), "handedness: left or right")
    for name in ("body_quat_wxyz", "skin_bind_quat_wxyz"):
        if name in scene:
            norm = np.linalg.norm(scene[name], axis=-1)
            _require((abs(norm - 1) < _UNIT_TOLERANCE).all(), f"{name} must be unit")
    if "skin_weight" in scene:
        weight = scene["skin_weight"]
        _require(
            (weight >= 0).all() and (abs(weight.sum(1) - 1) < _UNIT_TOLERANCE).all(),
            "skin_weight must be positive and sum to one per vertex",
        )
    if "skin_faces" in scene:
        _require_normals(scene["skin_vertices_m"], scene["skin_faces"])
    if "load_kind" in scene:
        kinds = set(scene["load_kind"].tolist())
        _require(kinds <= {"force", "moment"}, "load_kind must be force or moment")
        rows = [scene[n].tolist() for n in ("load_names", "load_kind", "load_case")]
        _require(
            len(set(zip(*rows, strict=True))) == len(rows[0]),
            "load_names, load_kind and load_case together must not repeat",
        )
    if "segment_mass_kg" in scene:
        segment_shapes(scene)
    return scene


def _require_normals(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Refuse a mesh whose bind pose gives a used vertex no normal to light."""
    first, second, third = (vertices[faces[:, k]] for k in range(3))
    made = np.cross(second - first, third - first)
    total = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(total, faces[:, k], made)
    used = np.unique(faces)
    bare = used[~total[used].any(axis=1)]
    if bare.size:
        raise ValueError(f"skin_faces leaves vertex {bare[0]} without a face with area")


def segment_shapes(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Semi-axes [S, 3] and axis directions [S, 3, 3] of the segments' ellipsoids.

    Raises:
        ValueError: Naming ``segment_mass_kg`` or ``segment_inertia_kg_m2``.
    """
    _require(
        "segment_mass_kg" in scene, "segment_mass_kg: the scene has no segments layer"
    )
    _require(
        "segment_inertia_kg_m2" in scene,
        "segment_inertia_kg_m2: the scene has no segments layer",
    )
    masses = scene["segment_mass_kg"]
    _require((masses > 0).all(), "segment_mass_kg must be positive")
    semi_axes, axes = [], []
    pairs = zip(masses, scene["segment_inertia_kg_m2"], strict=True)
    for index, (mass, tensor) in enumerate(pairs):
        try:
            solid = inertia_ellipsoid(float(mass), tensor)
            semi_axes.append(solid.semi_axes_m)
        except ValueError as error:
            raise ValueError(f"segment_inertia_kg_m2[{index}]: {error}") from error
        axes.append(solid.axes)
    return np.array(semi_axes), np.array(axes)


def load_scene(path: Path) -> Scene:
    """Read and validate a scene file; ``ValueError`` if it is not one."""
    _require(path.is_file(), f"no scene file {path}")
    try:
        with np.load(path, allow_pickle=False) as stored:
            given = {name: stored[name] for name in stored.files}
    except (
        EOFError,
        OSError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
        zlib.error,
    ) as error:
        raise ValueError(f"{path.name} is not a readable .npz file") from error
    return validate_scene(given)
