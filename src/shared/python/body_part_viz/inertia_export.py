"""Export the solids behind the dynamics as inertia-equivalent ellipsoids (#18129).

Geometry comes only from the specification bytes and poses only from the forward
kinematics passed in. ``visual_hints`` and skin meshes are never read.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.biomechanics.club_inertia_partition import (
    RigidInertia,
    combine_inertias,
    is_hand_solid,
)
from src.shared.python.body_part_viz.inertia_geometry import (
    finite_real_array,
    inertia_ellipsoid,
)

NOTICE = "Inertia-equivalent shapes - geometry and dynamics unqualified"
SIZE_NOTE = "Size shows inertia per unit mass, not mass"
HANDS_NOTE = "Hands are rigid with the club"
SMALL_SEMI_AXIS_M = 0.010

BodyPoses = Callable[[np.ndarray], Mapping[str, np.ndarray]]

_LEG_BODIES = ("femur_", "tibia_", "talus_", "calcn_", "toes_")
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
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "inertia_view.json").open("x", encoding="utf-8") as file:
            json.dump(self.document, file, indent=2)
        rows = self.document["solids"]
        with (directory / "inertia_solids.csv").open(
            "x", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (directory / "inertia_view.npz").open("xb") as stream:
            np.savez(
                stream,
                sample_ids=self.sample_ids,
                semi_axes_m=self.semi_axes_m,
                positions_m=self.positions_m,
                rotations=self.rotations,
                whole_body_com_m=self.whole_body_com_m,
            )


def _source(spec: Mapping[str, Any], body: str, solid: str) -> str:
    """Where the spec says this solid came from, or ``unknown``."""
    leaf = solid.rsplit("/", 1)[-1]
    club = spec.get("club") or {}
    if body.startswith(_LEG_BODIES) and spec.get("lower_limb_provenance"):
        return "Rajagopal et al. 2016, scaled"
    segments = (spec.get("anthropometry") or {}).get("segments", {})
    if _DE_LEVA_SOLIDS.get(leaf) in segments and spec.get("de_leva_table_sha256"):
        return "de Leva 1996, scaled"
    if "/Club/" in solid and not is_hand_solid(solid) and club.get("name"):
        return f"club specification {club['name']}"
    return "unknown"


def _mass(solid: Mapping[str, Any]) -> float:
    mass = finite_real_array(solid["mass_kg"], "mass_kg")
    if mass.shape != ():
        raise ValueError(f"mass_kg of {solid['name']} must be one number")
    return float(mass)


def _placed(solid: Mapping[str, Any]) -> RigidInertia:
    own = RigidInertia(
        _mass(solid),
        finite_real_array(solid["com_m"], "com_m").tolist(),
        finite_real_array(solid["inertia_com_kg_m2"], "inertia_com_kg_m2"),
    )
    return own.expressed_in(finite_real_array(solid["placement"], "placement"))


def _solid_record(
    spec: Mapping[str, Any], body: str, name: str, placed: RigidInertia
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
    return {
        "solid": name,
        "body": body,
        "mass_kg": placed.mass_kg,
        "com_in_body_m": list(placed.com_m),
        "principal_moments_kg_m2": shape.principal_moments_kg_m2.tolist(),
        "semi_axes_m": shape.semi_axes_m.tolist() if shape.physical else None,
        "squared_semi_axes_m2": shape.squared_semi_axes_m2.tolist(),
        "source": _source(spec, body, name),
        "flags": flags,
    }, shape.axes


def _body_record(body: str, solids: list[RigidInertia]) -> dict[str, Any]:
    total = combine_inertias(solids)
    return {
        "body": body,
        "mass_kg": total.mass_kg,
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
            solid has mass or a body has no pose.
    """
    spec = json.loads(spec_bytes)
    q = finite_real_array(configurations, "configurations")
    if q.ndim != 2 or q.shape[1] != len(spec["coordinate_order"]) or not len(q):
        raise ValueError("configurations must be (samples, spec coordinates)")
    ids = np.arange(len(q)) if sample_ids is None else sample_ids
    if finite_real_array(ids, "sample_ids").shape != (len(q),):
        raise ValueError("configurations and sample_ids must be paired")
    records, axes, bodies, massless = [], [], [], []
    for body in spec["bodies"]:
        placed = []
        for solid in body.get("solids", []):
            if _mass(solid) == 0.0:
                massless.append(solid["name"])
                continue
            placed.append(_placed(solid))
            row, frame = _solid_record(spec, body["name"], solid["name"], placed[-1])
            records.append(row)
            axes.append(frame)
        if placed:
            bodies.append(_body_record(body["name"], placed))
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
        "solids": records,
        "bodies": bodies,
        "massless_solids": massless,
    }
    semi_axes = [r["semi_axes_m"] or [np.nan] * 3 for r in records]
    com = np.einsum("j,ijk->ik", masses, positions) / masses.sum()
    return InertiaView(
        document, np.asarray(ids), np.array(semi_axes), positions, rotations, com
    )
