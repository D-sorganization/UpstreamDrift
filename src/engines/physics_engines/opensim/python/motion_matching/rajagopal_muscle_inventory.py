"""Track B Rajagopal 80-muscle inventory pin and gate (#15793 A5).

Track B of the OpenSim catch-up epic is the published Rajagopal et al. (2016)
full-body model.  Before any scaling, RRA, or Moco step can be trusted, the
model must carry exactly the published muscle set:

* :data:`RAJAGOPAL2016_MUSCLE_INVENTORY` pins the 80 muscle names read from
  ``Rajagopal2016.osim`` (opensim-org/opensim-models,
  ``Models/Rajagopal/Rajagopal2016.osim``, sha256
  :data:`RAJAGOPAL2016_SHA256`): 40 lower-limb units per side, all
  ``Millard2012EquilibriumMuscle``, plus 17 ``CoordinateActuator`` reserves.
* :func:`verify_muscle_inventory` fails closed unless a model carries exactly
  that set: no missing, unexpected, duplicate, unpaired, or re-classed muscle.
* :func:`verify_rajagopal_source_digest` pins the source bytes.

Moment-arm verification needs an OpenSim runtime and is a later A5 slice.

Design by Contract:
    Preconditions: the expected inventory is a non-empty sequence of unique,
        non-blank names.
    Postconditions: the report is frozen and ``passed`` is ``True`` only when
        ``violations`` is empty; an unreadable file never passes.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from src.engines.physics_engines.opensim.python.motion_matching.skeleton_dimension_audit import (
    OsimSkeletonAuditReport,
    _load_osim,
)

RAJAGOPAL2016_SOURCE_URL: Final[str] = (
    "https://raw.githubusercontent.com/opensim-org/opensim-models/master/"
    "Models/Rajagopal/Rajagopal2016.osim"
)
#: sha256 of the published file retrieved 2026-12-03 (874 820 bytes).
RAJAGOPAL2016_SHA256: Final[str] = (
    "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4"
)
RAJAGOPAL2016_MUSCLE_CLASS: Final[str] = "Millard2012EquilibriumMuscle"
EXPECTED_MUSCLE_COUNT: Final[int] = 80
_SIDES: Final[tuple[str, str]] = ("r", "l")
_MUSCLE_STEMS: Final[tuple[str, ...]] = (
    "addbrev", "addlong", "addmagDist", "addmagIsch", "addmagMid",
    "addmagProx", "bflh", "bfsh", "edl", "ehl", "fdl", "fhl", "gaslat",
    "gasmed", "glmax1", "glmax2", "glmax3", "glmed1", "glmed2", "glmed3",
    "glmin1", "glmin2", "glmin3", "grac", "iliacus", "perbrev", "perlong",
    "piri", "psoas", "recfem", "sart", "semimem", "semiten", "soleus", "tfl",
    "tibant", "tibpost", "vasint", "vaslat", "vasmed",
)  # fmt: skip
#: The 80 muscles in file order: all right-side units, then all left-side.
RAJAGOPAL2016_MUSCLE_INVENTORY: Final[tuple[str, ...]] = tuple(
    f"{stem}_{side}" for side in _SIDES for stem in _MUSCLE_STEMS
)
_RESERVE_STEMS: Final[tuple[str, ...]] = (
    "shoulder_flex", "shoulder_add", "shoulder_rot", "elbow_flex", "pro_sup",
    "wrist_flex", "wrist_dev",
)  # fmt: skip
RAJAGOPAL2016_RESERVE_ACTUATORS: Final[tuple[str, ...]] = (
    "lumbar_ext",
    "lumbar_bend",
    "lumbar_rot",
    *(f"{stem}_{side}" for side in _SIDES for stem in _RESERVE_STEMS),
)


@dataclass(frozen=True)
class MuscleInventoryReport:
    """Fail-closed comparison of a model's muscles against a pinned inventory."""

    passed: bool
    model_path: str
    model_name: str
    muscle_count: int
    muscle_classes: Mapping[str, int]
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    duplicates: tuple[str, ...] = ()
    unpaired: tuple[str, ...] = ()
    violations: tuple[str, ...] = ()


def _validated_inventory(expected: Sequence[str]) -> tuple[str, ...]:
    """Return ``expected`` as a tuple after checking names are unique, non-blank."""
    names = tuple(expected)
    if not names:
        raise ValueError("expected inventory must be non-empty")
    if any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("expected inventory names must be non-blank strings")
    if len(set(names)) != len(names):
        raise ValueError("expected inventory names must be unique")
    return names


def _unpaired(names: set[str]) -> tuple[str, ...]:
    """Return sided names whose opposite-side counterpart is absent."""
    swap = {"_r": "_l", "_l": "_r"}
    return tuple(
        sorted(
            n for n in names if n[-2:] in swap and n[:-2] + swap[n[-2:]] not in names
        )
    )


def verify_muscle_inventory(
    osim_path: Path | str,
    *,
    expected: Sequence[str] = RAJAGOPAL2016_MUSCLE_INVENTORY,
    muscle_class: str = RAJAGOPAL2016_MUSCLE_CLASS,
) -> MuscleInventoryReport:
    """Verify a ``.osim`` ForceSet carries exactly the ``expected`` muscle set."""
    names_expected = _validated_inventory(expected)
    path = Path(osim_path)
    model = _load_osim(path)
    if isinstance(model, OsimSkeletonAuditReport):
        return MuscleInventoryReport(
            False, str(path), "", 0, MappingProxyType({}), violations=model.violations
        )
    found = [
        (f.attrib.get("name", ""), f.tag)
        for f in model.findall("./ForceSet/objects/*")
        if f.tag.endswith("Muscle")
    ]
    names = [n for n, _ in found]
    classes = Counter(cls for _, cls in found)
    present, want = set(names), set(names_expected)
    missing = tuple(n for n in names_expected if n not in present)
    unexpected = tuple(sorted(present - want))
    duplicates = tuple(sorted(n for n, c in Counter(names).items() if c > 1))
    unpaired = _unpaired(present)
    viols: list[str] = []
    if len(names) != len(names_expected):
        viols.append(f"muscle_count:{len(names)}!={len(names_expected)}")
    viols += [f"missing:{n}" for n in missing]
    viols += [f"unexpected:{n}" for n in unexpected]
    viols += [f"duplicate:{n}" for n in duplicates]
    viols += [f"unpaired:{n}" for n in unpaired]
    viols += [f"muscle_class:{c}" for c in sorted(classes) if c != muscle_class]
    return MuscleInventoryReport(
        not viols,
        str(path),
        model.attrib.get("name", ""),
        len(names),
        MappingProxyType(dict(classes)),
        missing,
        unexpected,
        duplicates,
        unpaired,
        tuple(viols),
    )


def verify_rajagopal_source_digest(
    osim_path: Path | str, *, expected_sha256: str = RAJAGOPAL2016_SHA256
) -> str:
    """Return the file's sha256, raising unless it matches the pinned digest."""
    path = Path(osim_path)
    if not path.is_file():
        raise ValueError(f"Rajagopal source model not found: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"Rajagopal source sha256 {digest} != pinned {expected_sha256}"
        )
    return digest
