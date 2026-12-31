"""Opt-in, unvalidated regional trunk replay from a rigid v1 bundle (#18151).

Run with `python3 -m src.shared.python.motion_matching.de_leva_trunk V1.npz V2.npz`.
The two regional rotations are inferred from a prior. No independent thorax
measurement or joint power is recovered by this conversion.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from src.shared.python.body_segment_parameters.de_leva_1996 import (
    table4_row,
    table4_sha256,
)
from src.shared.python.motion_matching.anthropometric_geometry import (
    GIRDLE_MASS_FROM_UPPER_TRUNK,
    _segment_solid,
)
from src.shared.python.motion_matching.anthropometry import (
    DE_LEVA_ROWS,
    de_leva_table_dict,
)
from src.shared.python.motion_matching.full_body_migration import (
    TrunkMigrator,
)
from src.shared.python.motion_matching.full_body_schema import assumed_trunk_motion
from src.shared.python.motion_matching.full_body_spec import (
    canonical_sha256,
    upper_body_slice,
)
from src.shared.python.motion_matching.full_body_v2 import (
    TrunkJointLocations,
    V2_TRUNK,
    derive_full_body_v2_spec,
    neutral_body_poses,
    trunk_bodies,
    validate_full_body_v2_spec,
)
from src.shared.python.motion_matching.full_body_v2_geometry import (
    c7t1_landmark,
    hjc_midpoint,
)
from src.shared.python.motion_matching.same_input import InputBundle
from src.shared.python.motion_matching.trunk_mass_audit import audit_trunk_girdle_mass

# Cranial to caudal. The row identifies both ends and the COM origin.
_PARTS = (
    ("upper_trunk", "thorax", "upper_trunk"),
    ("middle_trunk", "lumbar", "middle_trunk"),
    ("lower_trunk", "pelvis", "pelvis"),
)
_QUALIFICATION = "de Leva-derived estimate, unvalidated"


def _xyz(point: np.ndarray) -> tuple[float, float, float]:
    x, y, z = point.tolist()
    return x, y, z


def _locations(v1: Mapping[str, Any]) -> TrunkJointLocations:
    cervicale, midhip = c7t1_landmark(v1), hjc_midpoint(v1)
    span = midhip - cervicale
    distance = float(np.linalg.norm(span))
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("CERV and MIDH must define a finite, nonzero trunk")
    whole = table4_row(DE_LEVA_ROWS["trunk"], "male")
    points = {"CERV": cervicale}
    segments = {}
    for segment, _, _ in _PARTS:
        row = table4_row(DE_LEVA_ROWS[segment], "male")
        start = points[row.origin]
        end = start + span * (row.length_m / whole.length_m)
        points[row.other] = end
        segments[segment] = {
            "row": row.row_id,
            "origin": row.origin,
            "other": row.other,
            "origin_m": start.tolist(),
            "other_m": end.tolist(),
            "mass_fraction": row.mass_fraction,
        }
    if not np.allclose(points["MIDH"], midhip, atol=1e-12, rtol=0):
        raise ValueError("de Leva part lengths do not close at MIDH")
    return TrunkJointLocations(
        _xyz(points["OMPH"]),
        _xyz(points["XYPH"]),
        "De Leva Table 4 male lengths scaled to the neutral CERV–MIDH span. "
        "OMPH and XYPH are regional pivot proxies, not measured vertebral centres.",
        {
            "segments": segments,
            "frame": "neutral pelvis",
            "table4_sha256": table4_sha256(),
            "length_scale": distance / whole.length_m,
        },
    )


def _rebuild_solids(model: dict[str, Any]) -> None:
    audit = audit_trunk_girdle_mass(model)
    girdle = audit.segment_mass_kg["clavicle"]
    upper = audit.table_segment_mass_kg["upper_trunk"]
    if girdle >= upper:
        raise ValueError("clavicle mass exhausts the de Leva upper trunk")
    roles = trunk_bodies(model)
    bodies = {body["name"]: body for body in model["bodies"]}
    poses = neutral_body_poses(model)
    parts = model["trunk_topology"]["locations_evidence"]["segments"]
    for segment, role, leaf in _PARTS:
        body = roles[role]
        solids = bodies[body]["solids"]
        candidates = [s for s in solids if s["name"].endswith("/" + leaf)]
        if len(candidates) != 1:
            raise ValueError(f"expected one {leaf} solid on {role}")
        solid = candidates[0]
        local = np.linalg.inv(poses[body]) @ poses[roles["pelvis"]]
        part = parts[segment]
        origin = local @ np.append(part["origin_m"], 1.0)
        other = local @ np.append(part["other_m"], 1.0)
        # Table 4 already includes the two retained shoulder links.
        share = 1.0 - girdle / upper if role == "thorax" else 1.0
        solid.update(
            _segment_solid(
                solid["name"],
                segment,
                audit.stature_m,
                audit.mass_kg,
                origin[:3],
                other[:3],
                share=share,
            )
        )
        part.update(
            body=body,
            solid_mass_kg=solid["mass_kg"],
            included_clavicle_mass_kg=girdle if role == "thorax" else 0.0,
        )
    model["subject"]["shoulder_girdle_mass"] = GIRDLE_MASS_FROM_UPPER_TRUNK
    if not audit_trunk_girdle_mass(model, tolerance_kg=1e-10).within_tolerance:
        raise ValueError("regional solids do not close the de Leva trunk mass budget")


def derive_de_leva_trunk(v1: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new v2 model with Table 4 parts and an assumed motion source.

    Requires a v1 anthropometric model with bilateral hip centres and a neck.
    Preserves non-trunk geometry and the source identity. The new upper-body
    slice must validate and the regional budget includes the clavicles once.
    """
    audit_trunk_girdle_mass(v1)
    source_table = v1.get("anthropometry")
    if (
        not isinstance(source_table, Mapping)
        or not isinstance(source_table.get("segments"), Mapping)
        or not source_table.get("de_leva_table_sha256")
    ):
        raise ValueError("anthropometry requires its segment table and source digest")
    model = derive_full_body_v2_spec(v1, _locations(v1), provenance=_QUALIFICATION)
    _rebuild_solids(model)
    # Other segments may be from a legacy table. Do not relabel their inputs.
    table = model["anthropometry"]
    table["source_table_sha256"] = table["de_leva_table_sha256"]
    current = de_leva_table_dict()
    for name in ("trunk", *(part[0] for part in _PARTS)):
        table["segments"][name] = current[name]
    digest = canonical_sha256(table["segments"])
    table["de_leva_table_sha256"] = model["de_leva_table_sha256"] = digest
    model["subject"]["de_leva_table_sha256"] = digest
    model["trunk_motion"] = assumed_trunk_motion()
    model["qualification"] = _QUALIFICATION
    upper = upper_body_slice(model)
    model["upper_body_sha256"] = canonical_sha256(upper)
    validate_full_body_v2_spec(model, upper)
    return model


def split_bundle(source: InputBundle) -> InputBundle:
    """Migrate a v1 trajectory into a labelled, zero-effort kinematic replay.

    Refuse one-state inputs and failed rotation solves. Preserve velocities
    outside the split. Regional rates use unwrapped angle differences.
    """
    if not isinstance(source, InputBundle):
        raise TypeError("source must be an InputBundle")
    if source.steps < 1:
        raise ValueError("regional replay needs at least two samples")
    v1 = json.loads(source.spec_bytes)
    model = derive_de_leva_trunk(v1)
    report = TrunkMigrator(v1, model).migrate_trajectory(
        source.reference_q, source.coordinate_order
    )
    motion = model["trunk_motion"]
    if not report.converged.all() or report.distribution_source != motion["source"]:
        raise ValueError("regional motion migration failed or prior changed")
    q = report.q_v2
    v = np.empty_like(q)
    for i, name in enumerate(report.coordinate_order):
        if name in V2_TRUNK.coordinates:
            v[:, i] = np.gradient(np.unwrap(q[:, i]), source.dt_s)
        else:
            v[:, i] = source.reference_v[:, source.coordinate_order.index(name)]
    return InputBundle(
        spec_bytes=json.dumps(model, sort_keys=True, allow_nan=False).encode(),
        coordinate_order=report.coordinate_order,
        dt_s=source.dt_s,
        q0=q[0],
        v0=v[0],
        efforts=np.zeros_like(q[1:]),
        reference_q=q,
        reference_v=v,
        reference_engine="kinematic_trunk_migration",
        provenance={
            "trunk_motion": motion,
            "migration": report.as_document(),
            "source_spec_bytes_sha256": source.spec_sha256,
            "qualification": _QUALIFICATION,
            "efforts": "zero for kinematic replay",
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Write one new, self-contained NPZ without replacing an existing file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.out.suffix != ".npz":
        parser.error("output must be an .npz bundle")
    if args.out.exists():
        raise FileExistsError(args.out)
    migrated = split_bundle(InputBundle.load(args.source))

    with TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / "regional.npz"
        migrated.save(staged)
        os.link(staged, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
