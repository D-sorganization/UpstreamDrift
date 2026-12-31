"""Input contract of the kinetics showcase: one ``.npz`` file of SI arrays.

World frame, z up; ``T`` samples, ``B`` bodies, ``K`` external loads. The file
holds only the interval to show, with kinetics that can be trusted: nothing
here trims or filters. Joint ``i`` carries body ``i``; its force is the one the
parent body puts on body ``i``. ``_ztcf`` is the zero-torque part at the
recorded state and ``_zvcf`` the remainder (SPEC.md section 4).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TypeAlias
import zipfile
import zlib

import numpy as np

Arrays: TypeAlias = Mapping[str, np.ndarray]
CASES = {"": "Total", "_ztcf": "ZTCF", "_zvcf": "ZVCF"}
#: Field name -> shape; letters are sizes shared by the whole file.
FIELDS: dict[str, tuple[str | int, ...]] = {
    "t": ("T",),
    "hands_vel": ("T", 3),
    **{f"grip_F{case}": ("T", 3) for case in CASES},
    "club_mass": (),
    "club_p": ("T", 3),
    "joint_names": ("B",),
    **{f"joint_F{case}": ("T", "B", 3) for case in CASES},
    "body_mass": ("B",),
    "body_parent": ("B",),
    "body_acom": ("T", "B", 3),
    "external_F": ("T", "K", 3),
    "external_body": ("K",),
}


#: Accepted NumPy dtype kinds; every other field takes real numbers ("fiu").
KINDS = {"joint_names": "US", "body_parent": "iu", "external_body": "iu"}
_UNREADABLE = (OSError, EOFError, zipfile.BadZipFile, zlib.error)


def load_arrays(path: Path, names: Iterable[str]) -> dict[str, np.ndarray]:
    """Read ``names`` (:data:`FIELDS` keys) from ``path``; else ``ValueError``.

    Postcondition: declared shapes and dtypes (real fields as ``float64``), finite
    numbers, at least one body, physical masses and a strictly increasing ``t``.
    """
    if not path.is_file():
        raise ValueError(f"input file not found: {path}")
    names, unreadable = tuple(names), f"{path.name} is not a readable .npz file"
    if not zipfile.is_zipfile(path):
        raise ValueError(unreadable)
    try:
        with np.load(path, allow_pickle=False) as stored:
            arrays = {n: np.asarray(stored[n]) for n in names if n in stored.files}
    except _UNREADABLE as error:
        raise ValueError(f"{unreadable}: {error}") from error
    if missing := [name for name in names if name not in arrays]:
        raise ValueError(f"{path.name} lacks these arrays: {', '.join(missing)}")
    sizes: dict[str | int, int] = {3: 3}
    for name, array in arrays.items():
        spec = FIELDS[name]
        if array.ndim != len(spec) or any(
            sizes.setdefault(dim, size) != size
            for dim, size in zip(spec, array.shape, strict=True)
        ):
            raise ValueError(f"{name} has shape {array.shape}, expected {spec}")
        kinds = KINDS.get(name, "fiu")
        if array.dtype.kind not in kinds:
            raise ValueError(f"{name} has dtype {array.dtype}, expected kind {kinds}")
        if kinds == "fiu":
            arrays[name] = array.astype(np.float64)
            if not np.isfinite(arrays[name]).all():
                raise ValueError(f"{name} contains non-finite values")
    if sizes.get("B", 1) < 1:
        raise ValueError("joint_names and body arrays need at least one body")
    if np.any(arrays.get("club_mass", 1.0) <= 0.0):
        raise ValueError("club_mass: mass must be positive")
    if np.any(arrays.get("body_mass", 0.0) < 0.0):
        raise ValueError("body_mass: mass must not be negative")
    if arrays["t"].size < 2 or np.any(np.diff(arrays["t"]) <= 0.0):
        raise ValueError("t must be strictly increasing with at least two samples")
    return arrays
