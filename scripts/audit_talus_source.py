"""Compare both v2 tali with the public OpenSim model and historical receipt."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.body_part_viz.inertia_geometry import (
    finite_real_array,
    inertia_ellipsoid,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256
from src.shared.python.opensim_parity.osim_xml_wellformedness_gate import (
    R_UD_FROM_OSIM,
    OsimBodySummaryV1,
    inspect_osim_xml_model,
)

_ROOT = Path(__file__).resolve().parents[1]
MODELS = _ROOT / "docs/development/full_body_models"
_OSIM = Path("src/engines/physics_engines/opensim/models/golf_humanoid.osim")


def _compare(source: OsimBodySummaryV1, solid: dict[str, Any]) -> dict[str, Any]:
    """Undo the inspector's Y-up to Z-up rotation for the native body frame."""
    rotation = R_UD_FROM_OSIM
    tensor = rotation.T @ source.inertia_z_up_kgm2 @ rotation
    expected = {
        "mass_kg": source.mass_kg,
        "com_m": rotation.T @ source.com_z_up_m,
        "inertia_com_kg_m2": tensor,
        "placement": np.eye(4),
    }
    differences = [
        key
        for key, value in expected.items()
        if not np.array_equal(finite_real_array(solid.get(key), key), value)
    ]
    shape = inertia_ellipsoid(source.mass_kg, tensor)
    return {
        "mass_kg": source.mass_kg,
        "inertia_com_kg_m2": tensor.tolist(),
        "radii_of_gyration_m": np.sqrt(
            shape.principal_moments_kg_m2 / source.mass_kg
        ).tolist(),
        "diameters_m": (2 * shape.semi_axes_m).tolist(),
        "differences": differences,
    }


def audit_talus(spec_path: Path = MODELS / "full_body_spec_v2.json") -> dict[str, Any]:
    """Compare talus fields, whole-spec content and file bytes independently.

    Require one source body and one target body with a single solid per side.
    Sizes always describe the packaged source, even if the target differs.
    """
    source = inspect_osim_xml_model(_ROOT / _OSIM)
    raw = spec_path.read_bytes()
    spec = json.loads(raw)
    targets = spec["bodies"]
    rows = {}
    for name in ("talus_l", "talus_r"):
        bodies = [body for body in source.bodies if body.name == name]
        matches = [body for body in targets if body["name"] == name]
        if len(bodies) != 1 or len(matches) != 1 or len(matches[0]["solids"]) != 1:
            raise ValueError(
                f"Expected exactly one source body and one solid for {name}"
            )
        rows[name] = _compare(bodies[0], matches[0]["solids"][0])

    receipt = json.loads((MODELS / "build_receipt_v2.json").read_bytes())
    inputs = {key.replace("\\", "/"): value for key, value in receipt["inputs"].items()}
    recorded = {"osim": inputs[_OSIM.as_posix()], "spec": receipt["spec_file_sha256"]}
    current = {"osim": source.file_sha256, "spec": hashlib.sha256(raw).hexdigest()}
    content = canonical_sha256(spec)
    return {
        "bodies": rows,
        "matches_packaged_values": all(not row["differences"] for row in rows.values()),
        "current_sha256": current,
        "receipt_sha256": recorded,
        "matches_receipt_bytes": current == recorded,
        "spec_content_sha256": content,
        "receipt_spec_content_sha256": receipt["spec_sha256"],
        "matches_receipt_spec_content": content == receipt["spec_sha256"],
    }


if __name__ == "__main__":
    report = audit_talus()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["matches_packaged_values"] else 1)
