"""Export the solids behind the dynamics as inertia-equivalent ellipsoids (#18129).

Geometry comes only from the specification bytes and poses only from the forward
kinematics passed in. ``visual_hints`` and skin meshes are never read.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.biomechanics.club_inertia_partition import (
    MASS_CHECK_TOLERANCE_KG,
    RigidInertia,
    combine_inertias,
    is_hand_solid,
)
from src.shared.python.body_part_viz.inertia_geometry import (
    finite_real_array,
    inertia_ellipsoid,
)
from src.shared.python.motion_matching.anthropometric_geometry import (
    CLAVICLE_UPPER_ARM_SHARE,
    GIRDLE_MASS_FROM_UPPER_TRUNK,
)
from src.shared.python.motion_matching.full_body_schema import (
    TRUNK_MOTION_NOTICE,
    trunk_motion_record,
)

NOTICE = "Inertia-equivalent shapes - geometry and dynamics unqualified"
SIZE_NOTE = "Size shows inertia per unit mass, not mass"
HANDS_NOTE = "Hands are rigid with the club"
SMALL_SEMI_AXIS_M = 0.010

BodyPoses = Callable[[np.ndarray], Mapping[str, np.ndarray]]

_LEG_SEGMENTS = {
    "femur": "thigh",
    "tibia": "shank",
    "talus": "foot",
    "calcn": "foot",
    "toes": "foot",
}
_BILATERAL = {"upper_arm", "forearm", "hand", "thigh", "shank", "foot"}
_DE_LEVA_SOLIDS = {
    "pelvis": "lower_trunk",
    "middle_trunk": "middle_trunk",
    "upper_trunk": "upper_trunk",
    "head": "head",
    "upper_arm": "upper_arm",
    "forearm_proximal": "forearm",
    "forearm_distal": "forearm",
}


@dataclass(frozen=True)
class InertiaView:
    """Static solid table plus sampled world poses; arrays are (sample, solid, ...)."""

    document: dict[str, Any]
    sample_ids: np.ndarray
    semi_axes_m: np.ndarray
    positions_m: np.ndarray
    rotations: np.ndarray
    whole_body_com_m: np.ndarray

    def write(self, directory: Path) -> None:
        """Write the JSON, CSV and NPZ; an existing export is never overwritten."""
        motion = trunk_motion_record(self.document)
        metadata: dict[str, Any] = (
            {"trunk_motion": json.dumps(motion, sort_keys=True)} if motion else {}
        )
        document = (
            {**self.document, "trunk_motion": motion} if motion else self.document
        )
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "inertia_view.json").open("x", encoding="utf-8") as file:
            json.dump(document, file, indent=2)
        rows = self.document["solids"]
        with (directory / "inertia_solids.csv").open(
            "x", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=[*rows[0], *metadata])
            writer.writeheader()
            writer.writerows({**row, **metadata} for row in rows)
        with (directory / "inertia_view.npz").open("xb") as stream:
            np.savez(
                stream,
                sample_ids=self.sample_ids,
                semi_axes_m=self.semi_axes_m,
                positions_m=self.positions_m,
                rotations=self.rotations,
                whole_body_com_m=self.whole_body_com_m,
                **metadata,
            )


_UNKNOWN = ("unknown", "untraced", "untraced")
_FIXED_HAND_KG = 0.5491357853472616  # native_geometry_spec_9967.json
_ClubBudget = dict[tuple[str, str], float]


def _matches(mass: float, expected: float | None) -> bool:
    return (
        expected is not None
        and expected > 0
        and abs(mass - expected) <= MASS_CHECK_TOLERANCE_KG
    )


def _club_budget(spec: Mapping[str, Any]) -> _ClubBudget:
    """Match each component to its carrier, including midpoint shaft links."""
    club = spec.get("club") or {}
    keys = ("head", "shaft", "grip", "total")
    masses = [club.get(f"{k}_mass_kg", math.nan) for k in keys]
    if not club.get("name") or not all(
        type(m) in (int, float) and 0 <= m < math.inf for m in masses
    ):
        return {}
    head, shaft, grip, total = masses
    if not _matches(math.fsum((head, shaft, grip)), total):
        return {}
    names = (b["name"] for b in spec["bodies"])
    root = next((b for b in names if b.endswith("/Club/Clubface Vector")), None)
    if not root:
        return {}
    parts = {(root, f"{root}/Grip"): grip}
    chain = club.get("shaft") or {}
    if not isinstance(chain, Mapping):
        return parts
    if chain.get("model", "rigid") == "rigid":
        parts[root, f"{root}/Rigid Shaft"] = shaft
        parts[root, f"{root}/Clubhead"] = head
    elif chain.get("model") == "chain" and chain.get("club_body") == root:
        n = chain.get("n_links")
        if type(n) is not int or not 1 <= n <= len(spec["bodies"]):
            return parts
        tip = f"{root}/Shaft Link {n - 1}"
        if tip != chain.get("tip_link"):
            return parts
        parts[tip, f"{root}/Clubhead"] = head
        parts[root, f"{root}/Shaft Root"] = shaft / (2 * n)
        for i in range(n):
            link = f"{root}/Shaft Link {i}"
            parts[link, link] = shaft / (2 * n if link == tip else n)
    return parts


def _body_budget(
    spec: Mapping[str, Any], targets: dict[str, float]
) -> dict[str, float | None]:
    """One entry per component. Legacy leg links have no individual reference mass."""
    parts: dict[str, float | None] = {}
    if spec.get("lower_limb_provenance"):
        parts = {f"{part}_{side}": None for part in _LEG_SEGMENTS for side in "lr"}
    if spec.get("schema_version") == "full-body-v1":
        parts["UpperTorsoBase/joint"] = 0.3
    if spec.get("schema_version") in ("full-body-v1", "full-body-v2"):
        for side in "LR":
            parts[f"Grip/{side}Hand"] = targets.get("hand", 0.0) / 2
            parts[f"Grip/{side}HandStandoff"] = 0.01
    if targets:
        arm = targets["upper_arm"] / 2
        clavicle = arm * CLAVICLE_UPPER_ARM_SHARE
        trunk = targets["upper_trunk"]
        if spec["subject"].get("shoulder_girdle_mass") == GIRDLE_MASS_FROM_UPPER_TRUNK:
            trunk -= 2 * clavicle
        parts["LowerTorso/pelvis"] = targets["lower_trunk"]
        parts["COMRod/middle_trunk"] = targets["middle_trunk"]
        parts["COMRod/upper_trunk"] = trunk
        parts["Head/head"] = targets["head"]
        for side, suffix in (("L", ""), ("R", "1")):
            parts[f"Hubto{side}S/clavicle"] = clavicle
            parts[f"{side}UpperArm/upper_arm"] = arm
            parts[f"Spherical Solid{suffix}/forearm_proximal"] = targets["forearm"] / 4
            parts[f"{side}LowerForearm/forearm_distal"] = targets["forearm"] / 4
    return parts


def _source(
    spec: Mapping[str, Any],
    body: str,
    solid: str,
    mass: float,
    equipment: _ClubBudget,
    parts: dict[str, float | None],
) -> tuple[str, str, str]:
    """Consume each declared component at most once."""
    if _matches(mass, equipment.get((body, solid))):
        del equipment[body, solid]
        return f"club specification {spec['club']['name']}", "equipment", "equipment"
    if solid == body and body in parts and parts[body] is None:
        del parts[body]
        source = str(spec["lower_limb_provenance"])
        return source, "legacy_scaled", _LEG_SEGMENTS[body.rsplit("_", 1)[0]]
    key = "/".join(solid.rsplit("/", 2)[-2:])
    leaf = key.rsplit("/", 1)[-1]
    lumbar = body == "trunk_lumbar" and spec.get("schema_version") == "full-body-v2"
    if not is_hand_solid(solid) and solid != f"{body}/{leaf}":
        if not lumbar or key != "COMRod/middle_trunk":
            return _UNKNOWN
    if key not in parts:
        return _UNKNOWN
    if not _matches(mass, parts[key]):
        if leaf.endswith("Hand") and _matches(mass, _FIXED_HAND_KG):
            del parts[key]
            return "Original grip assembly", "legacy_fixed", "hand"
        return _UNKNOWN
    del parts[key]
    if leaf.endswith("Hand"):
        return "Segment table, scaled", "table_derived", "hand"
    if leaf == "joint" or leaf.endswith("Standoff"):
        return "Joint or grip standoff", "placeholder", "placeholder"
    if leaf == "clavicle":
        return "Shoulder link from upper arm share", "table_derived", "shoulder_girdle"
    table = spec["anthropometry"].get("table", "Segment table")
    return f"{table}, scaled", "table_derived", _DE_LEVA_SOLIDS[leaf]


def _mass_totals(records: list[dict[str, Any]], field: str) -> dict[str, float]:
    """Sum disjoint solid masses by one classification, retaining unknowns."""
    groups: dict[str, list[float]] = defaultdict(list)
    for row in records:
        groups[row[field]].append(row["mass_kg"])
    return {group: math.fsum(values) for group, values in groups.items()}


def _targets(spec: Mapping[str, Any], subject: float | None) -> dict[str, float]:
    """Use the embedded whole-segment budget, never counting the trunk twice."""
    segments = (spec.get("anthropometry") or {}).get("segments", {})
    required = _BILATERAL.union(_DE_LEVA_SOLIDS.values())
    if (
        subject is None
        or not spec.get("de_leva_table_sha256")
        or not required.issubset(segments)
    ):
        return {}
    targets = {}
    for name in sorted(required):
        fraction = finite_real_array(
            segments[name].get("mass_fraction"), "mass_fraction"
        )
        if fraction.shape != () or not 0 < float(fraction) <= 1:
            raise ValueError("mass_fraction must be a scalar in (0, 1]")
        targets[name] = subject * float(fraction) * (2 if name in _BILATERAL else 1)
    return targets


def _subject_mass(spec: Mapping[str, Any]) -> float | None:
    metadata = spec.get("subject") or {}
    subject = _mass(metadata) if "mass_kg" in metadata else None
    if subject is not None and subject <= 0:
        raise ValueError("subject mass_kg must be positive")
    return subject


def _mass_ledger(
    subject: float | None, targets: dict[str, float], records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Reconcile the model against the stated subject, including non-human solids."""
    actual = _mass_totals(records, "mass_segment")
    rows = {}
    for name in sorted(actual.keys() | targets.keys()):
        mass = actual.get(name, 0.0)
        target = targets.get(name, 0.0) if targets else None
        rows[name] = {
            "mass_kg": mass,
            "target_kg": target,
            "delta_kg": mass - target if target is not None else None,
        }
    return {
        "subject_mass_kg": subject,
        "excess_kg": math.fsum(actual.values()) - subject
        if subject is not None
        else None,
        "untraced_mass_kg": actual.get("untraced", 0.0),
        "table_minus_subject_kg": math.fsum(targets.values()) - subject
        if targets and subject is not None
        else None,
        "segments": rows,
    }


def _mass(solid: Mapping[str, Any]) -> float:
    mass = finite_real_array(solid["mass_kg"], "mass_kg")
    if mass.shape != ():
        raise ValueError(f"{solid.get('name', 'subject')} mass_kg must be one number")
    return float(mass)


def _placed(solid: Mapping[str, Any]) -> RigidInertia:
    own = RigidInertia(
        _mass(solid),
        finite_real_array(solid["com_m"], "com_m").tolist(),
        finite_real_array(solid["inertia_com_kg_m2"], "inertia_com_kg_m2"),
    )
    return own.expressed_in(finite_real_array(solid["placement"], "placement"))


def _solid_record(
    body: str, name: str, placed: RigidInertia, attribution: tuple[str, str, str]
) -> tuple[dict[str, Any], np.ndarray]:
    """One table row in the body frame, and the ellipsoid axes in that frame."""
    shape = inertia_ellipsoid(placed.mass_kg, placed.inertia_com_kg_m2)
    flags = []
    if not shape.physical:
        flags.append("no real equivalent body")
    elif shape.semi_axes_m.max() < SMALL_SEMI_AXIS_M:
        flags.append("small solid, true size")
    if shape.axes_arbitrary:
        flags.append("near-equal moments, axis directions arbitrary")
    if is_hand_solid(name):
        flags.append(f"hand solid carried by {body.rsplit('/', 1)[-1]}")
    source, provenance, segment = attribution
    return {
        "solid": name,
        "body": body,
        "mass_kg": placed.mass_kg,
        "com_in_body_m": list(placed.com_m),
        "principal_moments_kg_m2": shape.principal_moments_kg_m2.tolist(),
        "semi_axes_m": shape.semi_axes_m.tolist() if shape.physical else None,
        "squared_semi_axes_m2": shape.squared_semi_axes_m2.tolist(),
        "source": source,
        "mass_source": provenance,
        "mass_segment": segment,
        "flags": flags,
    }, shape.axes


def _body_record(
    body: str, solids: list[RigidInertia], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    total = combine_inertias(solids)
    return {
        "body": body,
        "mass_kg": total.mass_kg,
        "mass_by_source_kg": _mass_totals(rows, "mass_source"),
        "com_in_body_m": list(total.com_m),
        "principal_moments_kg_m2": np.linalg.eigvalsh(total.inertia_com_kg_m2).tolist(),
    }


def build_inertia_view(
    spec_bytes: bytes,
    configurations: np.ndarray,
    body_poses: BodyPoses,
    sample_ids: np.ndarray | None = None,
) -> InertiaView:
    """Solid table and world poses for each configuration row.

    Args:
        spec_bytes: The exact specification bytes of the fit bundle.
        configurations: ``(samples, coordinates)`` in the spec coordinate order.
        body_poses: Physics forward kinematics: one row to 4x4 spec-body poses.
        sample_ids: Timeline value of each row (default the row number).

    Raises:
        ValueError: If shapes disagree, a value is not a finite real number, no
            solid has mass, a body has no pose, or supplied subject mass or
            segment mass fractions are invalid.
    """
    spec = json.loads(spec_bytes)
    motion = trunk_motion_record(spec)
    q = finite_real_array(configurations, "configurations")
    if q.ndim != 2 or q.shape[1] != len(spec["coordinate_order"]) or not len(q):
        raise ValueError("configurations must be (samples, spec coordinates)")
    ids = np.arange(len(q)) if sample_ids is None else sample_ids
    if finite_real_array(ids, "sample_ids").shape != (len(q),):
        raise ValueError("configurations and sample_ids must be paired")
    subject = _subject_mass(spec)
    targets = _targets(spec, subject)
    parts = _body_budget(spec, targets)
    equipment = _club_budget(spec)
    records, axes, bodies, massless = [], [], [], []
    for body in spec["bodies"]:
        placed = []
        body_rows = []
        for solid in body.get("solids", []):
            if _mass(solid) == 0.0:
                massless.append(solid["name"])
                continue
            placed.append(_placed(solid))
            attribution = _source(
                spec, body["name"], solid["name"], placed[-1].mass_kg, equipment, parts
            )
            row, frame = _solid_record(
                body["name"], solid["name"], placed[-1], attribution
            )
            body_rows.append(row)
            axes.append(frame)
        if placed:
            records.extend(body_rows)
            bodies.append(_body_record(body["name"], placed, body_rows))
    if not records:
        raise ValueError("The specification has no solid with mass")
    positions = np.empty((len(q), len(records), 3))
    rotations = np.empty((len(q), len(records), 3, 3))
    for i, row_q in enumerate(q):
        poses = body_poses(row_q)
        for j, record in enumerate(records):
            if record["body"] not in poses:
                raise ValueError(f"No pose for body {record['body']}")
            world = poses[record["body"]]
            positions[i, j] = world[:3, :3] @ record["com_in_body_m"] + world[:3, 3]
            rotations[i, j] = world[:3, :3] @ axes[j]
    masses = np.array([record["mass_kg"] for record in records])
    document = {
        "schema": "inertia-view/v1",
        "notice": NOTICE,
        "size_note": SIZE_NOTE,
        "hands_note": HANDS_NOTE,
        "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "trajectory_sha256": hashlib.sha256(q.astype("<f8").tobytes()).hexdigest(),
        "samples": len(q),
        "total_mass_kg": float(masses.sum()),
        "mass_ledger": _mass_ledger(subject, targets, records),
        "solids": records,
        "bodies": bodies,
        "massless_solids": massless,
    }
    if motion is not None:
        document["trunk_motion"] = motion
        document["notice"] = f"{TRUNK_MOTION_NOTICE}\n{NOTICE}"
    semi_axes = [r["semi_axes_m"] or [np.nan] * 3 for r in records]
    com = np.einsum("j,ijk->ik", masses, positions) / masses.sum()
    return InertiaView(
        document, np.asarray(ids), np.array(semi_axes), positions, rotations, com
    )
