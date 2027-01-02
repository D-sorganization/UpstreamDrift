"""Hashed, versioned kinematic manifest generator for full_body_skinned_flex_v2 (#17966)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.native_mjcf import transform
from src.shared.python.model_appearance import golfer_model_versions as gmv
from src.shared.python.motion_matching import (
    full_body_schema as fb_schema,
    full_body_spec as fb_spec,
    full_body_v2_geometry as fb_v2,
)
from src.shared.python.motion_matching.execution import golfer_reference_specs as grs

MANIFEST_SCHEMA_VERSION = "swinglab-kinematic-manifest-v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_AXES = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}
_ID_QUAT = [1.0, 0.0, 0.0, 0.0]


def _pose(m: np.ndarray) -> tuple[list[float], list[float]]:
    q = Rotation.from_matrix(m[:3, :3]).as_quat()
    return m[:3, 3].astype(float).tolist(), [float(q[i]) for i in (3, 0, 1, 2)]


def _check_vec(val: Any, n: int, lbl: str, *, unit: bool = False) -> None:
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence) or len(val) != n:
        raise ValueError(f"{lbl} must have length {n}")
    vec = [float(v) for v in val]
    if not all(math.isfinite(v) for v in vec):
        raise ValueError(f"{lbl} contains non-finite values")
    if unit and abs(math.hypot(*vec) - 1.0) > 1e-6:
        raise ValueError(f"{lbl} must have unit norm")


def _check_idx(val: Any, lo: int, hi: int, lbl: str) -> None:
    if not isinstance(val, int) or isinstance(val, bool) or not (lo <= val < hi):
        raise ValueError(f"{lbl} index {val!r} out of [{lo}, {hi})")


def _site(n: str, b: int, p: list[float], q: list[float], k: str) -> dict[str, Any]:
    return {"name": n, "body_index": b, "pos": p, "quat": q, "kind": k}


def _extract_tree(spec: Mapping[str, Any]) -> dict[str, Any]:
    coords = list(spec["coordinate_order"])
    c_idx = {name: i for i, name in enumerate(coords)}
    if len(c_idx) != len(coords):
        raise ValueError("Duplicate coordinate names in specification")
    world = {"name": "world", "parent_index": -1, "pos": [0.0] * 3, "quat": _ID_QUAT}
    bodies: list[dict[str, Any]] = [world]
    b_idx, offsets = {"world": 0}, {"world": np.eye(4)}
    joints: list[dict[str, Any]] = []
    seen: set[str] = set()

    for j in fb_spec.order_full_body_joints(spec):
        p, c = str(j["parent"]), str(j["child"])
        if p not in b_idx or c in b_idx:
            raise ValueError(f"Invalid kinematic tree edge {p!r} -> {c!r}")
        off = np.linalg.inv(transform(j["child_to_follower"]))
        pos, quat = _pose(offsets[p] @ transform(j["parent_to_base"]))
        ci = len(bodies)
        bodies.append({"name": c, "parent_index": b_idx[p], "pos": pos, "quat": quat})
        b_idx[c], offsets[c] = ci, off
        for prim in j["primitives"]:
            kind, cn = str(prim["primitive"]), str(prim["coordinate"])
            if kind not in ("Px", "Py", "Pz", "Rx", "Ry", "Rz") or cn in seen:
                raise ValueError(f"Invalid or duplicate primitive coordinate {cn!r}")
            if cn not in c_idx:
                raise ValueError(f"Coordinate {cn!r} absent from coordinate_order")
            seen.add(cn)
            jt = "slide" if kind[0] == "P" else "hinge"
            rec = {"name": cn, "body_index": ci, "qpos_index": c_idx[cn]}
            joints.append({**rec, "type": jt, "axis": _AXES[kind[1]], "pos": [0.0] * 3})

    if len(seen) != len(coords):
        raise ValueError("Joint primitives do not match coordinate_order inventory")
    if "femur_r" not in b_idx or "femur_l" not in b_idx:
        raise ValueError("Bilateral hip bodies femur_r and femur_l are required")

    sites: list[dict[str, Any]] = []
    cl = spec["closure"]
    for f in spec["frames"]:
        bn = str(f["body"])
        sp, sq = _pose(offsets[bn] @ transform(f["placement"]))
        sites.append(_site(str(f["name"]), b_idx[bn], sp, sq, "frame"))
    for s in ("a", "b"):
        bn = str(cl[f"body_{s}"])
        sp, sq = _pose(offsets[bn] @ transform(cl[f"placement_{s}"]))
        sites.append(_site(f"native_closure_{s}", b_idx[bn], sp, sq, "closure"))
    for sph in spec["contact"]["spheres"]:
        bn = str(sph["body"])
        t = offsets[bn]
        pm = (t[:3, :3] @ np.asarray(sph["position_m"], float) + t[:3, 3]).tolist()
        sites.append(
            _site(f"contact_site_{sph['name']}", b_idx[bn], pm, _ID_QUAT, "contact")
        )

    hjc = {
        "right": list(bodies[b_idx["femur_r"]]["pos"]),
        "left": list(bodies[b_idx["femur_l"]]["pos"]),
    }
    return {"bodies": bodies, "joints": joints, "sites": sites, "hjc_offsets_m": hjc}


def verify_kinematic_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate schema, topological ordering, numeric invariants, and SHA-256 hash."""
    if not isinstance(manifest, Mapping):
        raise ValueError("Manifest must be a mapping")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("Unsupported kinematic manifest schema_version")
    digest = manifest.get("manifest_hash")
    if not isinstance(digest, str) or not _SHA256_RE.match(digest):
        raise ValueError("Manifest requires a 64-hex manifest_hash")
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    if digest != fb_spec.canonical_sha256(unsigned):
        raise ValueError("Manifest hash mismatch")

    bodies = manifest.get("bodies")
    joints = manifest.get("joints")
    sites = manifest.get("sites")
    coords, nq = manifest.get("coordinate_order"), manifest.get("nq")
    if not isinstance(bodies, list) or not bodies or bodies[0].get("name") != "world":
        raise ValueError("Manifest bodies must start with world")
    if not (isinstance(joints, list) and isinstance(sites, list)):
        raise ValueError("Manifest requires list joints and sites")
    if not isinstance(coords, list) or not isinstance(nq, int):
        raise ValueError("Manifest requires list coordinate_order and int nq")
    if nq != len(coords) or nq != len(joints):
        raise ValueError("Manifest nq must match coordinate_order and joints length")

    for i, b in enumerate(bodies):
        pidx = b.get("parent_index")
        if i == 0 and pidx != -1:
            raise ValueError("world parent_index must be -1")
        if i > 0:
            _check_idx(pidx, 0, i, f"bodies[{i}].parent_index")
        _check_vec(b.get("pos"), 3, f"bodies[{i}].pos")
        _check_vec(b.get("quat"), 4, f"bodies[{i}].quat", unit=True)
    for j, jt in enumerate(joints):
        _check_idx(jt.get("body_index"), 1, len(bodies), f"joints[{j}].body_index")
        _check_idx(jt.get("qpos_index"), 0, nq, f"joints[{j}].qpos_index")
        if jt.get("type") not in ("slide", "hinge"):
            raise ValueError(f"Joint {j} has unsupported type {jt.get('type')!r}")
        _check_vec(jt.get("axis"), 3, f"joints[{j}].axis", unit=True)
        _check_vec(jt.get("pos"), 3, f"joints[{j}].pos")
    for s, st in enumerate(sites):
        _check_idx(st.get("body_index"), 0, len(bodies), f"sites[{s}].body_index")
        _check_vec(st.get("pos"), 3, f"sites[{s}].pos")
        _check_vec(st.get("quat"), 4, f"sites[{s}].quat", unit=True)


def build_kinematic_manifest(
    spec: Mapping[str, Any],
    *,
    club: str | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Build and hash a versioned kinematic manifest from a full-body-v2 spec."""
    fb_schema.require_full_body_schema(
        spec, consumer="SwingLab kinematic manifest", accepted=("full-body-v2",)
    )
    if not isinstance(spec.get("closure"), Mapping):
        raise ValueError("Full-body spec requires closure section")
    if not isinstance(spec.get("contact"), Mapping):
        raise ValueError("Full-body spec requires contact section")
    payload: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "model_version": model_version or str(gmv.current_golfer_model().version),
        "club": club or str(spec.get("club", {}).get("name", "custom")),
        "source_spec_sha256": fb_spec.canonical_sha256(spec),
        "nq": len(spec["coordinate_order"]),
        "coordinate_order": list(spec["coordinate_order"]),
        **_extract_tree(spec),
    }
    manifest = {**payload, "manifest_hash": fb_spec.canonical_sha256(payload)}
    verify_kinematic_manifest(manifest)
    return manifest


def build_default_kinematic_manifest(club: str = "driver") -> dict[str, Any]:
    """Build the canonical full_body_skinned_flex_v2 manifest for a reference club."""
    clubs = grs.reference_clubs()
    if club not in clubs:
        raise ValueError(f"Unknown reference club {club!r}; expected one of {clubs}")
    ver = str(gmv.current_golfer_model().version)
    v2 = fb_v2.derive_landmark_v2_spec(grs.reference_spec(club), provenance=ver)
    return build_kinematic_manifest(v2, club=club, model_version=ver)
