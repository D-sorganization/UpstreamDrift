"""Export the shared appearance spec to the GS3DX Simscape golfer (R9c, #12690).

The GS3DX golfer draws its body with massless ellipsoids built by
``gs3dx_build_human.m``. Until R9c those ellipsoids carried their own
hard-coded colours and radii, a third appearance source next to MuJoCo and the
shared spec. This script is the only bridge: it resolves the engine-neutral
``model_appearance`` spec (:func:`resolve_appearance`, :func:`section_size`)
and writes one versioned JSON file that MATLAB reads and applies. MATLAB holds
no colour or trunk-size literal and fails closed when the file is absent.

Frame contract (DbC)
    The spec sizes the trunk by a mediolateral (ML) semi-axis and an AP/ML
    aspect, independent of any body frame. The GS3DX trunk frames have z down
    the spine, so every ellipsoid is emitted as ``radii_m = [ML, AP, z]``
    with its x axis turned onto the hip or shoulder line by
    ``rotation_z_deg``: x is the mediolateral axis, y the anteroposterior
    axis. ``ML > AP`` is checked here and again, in the world frame at
    address, by ``exploratory_gs3dx/tests/test_gs3dx_appearance.m``.

The placement of each ellipsoid in the GS3DX frames (``offset_m``, the
spine-axis half length ``z_m``, the hip and shoulder line angles) is GS3DX
layout, not appearance, and is the only per-model data kept here. Visual only:
nothing in the file touches mass, inertia or joints.

Usage, from the repository root::

    PYTHONPATH=.:vendor/ud-tools/src python scripts/export_simscape_appearance.py
    PYTHONPATH=.:vendor/ud-tools/src python scripts/export_simscape_appearance.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "simscape-appearance/v1"
RECEIPT_SCHEMA_VERSION = "simscape-appearance-receipt/v1"
RENDER_RECEIPT_SCHEMA_VERSION = "simscape-appearance-render-receipt/v1"
# Every case of exploratory_gs3dx/tests/test_gs3dx_appearance.m; the receipt
# must show each one passed in R2025b.
REQUIRED_MATLAB_TESTS = (
    "reader_fails_closed",
    "builder_holds_no_appearance_literals",
    "applied_model_equals_the_file_and_the_dynamics_are_unchanged",
    "pelvis_wears_the_trousers_and_trunk_is_wider_than_deep_in_the_world",
)
REQUIRED_RENDER_VIEWS = ("face_on", "down_the_line")
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_BANNER_HEIGHT_PX = 44
_PANEL_GAP_PX = 16
# The R8 stills predate the light skin (#13163) and light shoe (#15280) defaults,
# so the panel must not claim the spec that the Simscape panel shows.
MUJOCO_STILL_LABEL = "MuJoCo (R8 still, 2026-10-16 colours, not the current spec)"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = (
    REPO_ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
)
DEFAULT_APPEARANCE = (
    REPO_ROOT / "docs/development/full_body_models/full_body_spec_v1.appearance.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab"
    "/exploratory_gs3dx/appearance/gs3dx_appearance.v1.json"
)
DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT / "docs/development/full_body_models/evidence/appearance/engines/simscape"
)
DEFAULT_MUJOCO_DIR = (
    REPO_ROOT
    / "docs/development/full_body_models/evidence/appearance/shared_appearance_spec"
)

ROLES = ("skin", "top", "pants", "shoe", "hand_left", "hand_right")
# role -> (anatomical part, mesh label prefix) whose resolved material it is.
_ROLE_SOURCE = {
    "skin": ("forearm", "skin"),
    "top": ("torso", "garment"),
    "pants": ("pelvis", "garment"),
    "shoe": ("foot", "garment"),
}
# Hand roles are anatomical sides; their material is the shared resolver's
# (bare skin by default, the glove when ``doc.glove`` names that side).
_HAND_ROLES = {"left": "hand_left", "right": "hand_right"}
_TRUNK_PARTS = {"LowerTorso": "pelvis", "COMRod": "torso"}

# GS3DX frame layout. Hip line 46.3 deg from x toward y on the lower trunk;
# shoulder line 17 deg on the upper trunk (docs/HUMAN.md). Trunk frames have z
# down the spine.
HIP_LINE_DEG = 46.3
SHOULDER_LINE_DEG = 17.0
_LOWER = "Hips and Torso Inputs/LowerTorso"
_UPPER = "Hips and Torso Inputs/UpperTorsoTop"


@dataclass(frozen=True)
class _Trunk:
    """Trunk ellipsoid: ML/AP from the spec section of ``spec_body``."""

    name: str
    parent: str
    spec_body: str
    role: str
    ml_frac: float
    ap_frac: float
    z_m: float
    offset_m: tuple[float, float, float]
    rotation_z_deg: float


@dataclass(frozen=True)
class _Limb:
    """Round ellipsoid: radius = library part radius x ``radial_scale``."""

    name: str
    parent: str
    part: str
    role: str
    radial_scale: float
    z_m: float


_TRUNK_LAYOUT = (
    _Trunk("Pelvis", _LOWER, "LowerTorso", "pants", 1, 1, 0.12,
           (-0.027, 0.027, 0.174), HIP_LINE_DEG),
    _Trunk("Abdomen", _LOWER, "LowerTorso", "top", 1, 1, 0.15,
           (-0.0135, 0.0135, -0.03), HIP_LINE_DEG),
    _Trunk("Chest", _UPPER, "COMRod", "top", 1, 1, 0.155,
           (0.0, 0.0, 0.03), SHOULDER_LINE_DEG),
    _Trunk("Trapezius", _UPPER, "COMRod", "top", 0.75, 0.75, 0.045,
           (0.005, -0.015, -0.125), SHOULDER_LINE_DEG),
)  # fmt: skip
_LIMB_LAYOUT = (
    _Limb("L Shoulder", "HubtoLS", "shoulder", "top", 1.0, 0.095),
    _Limb("R Shoulder", "HubtoRS", "shoulder", "top", 1.0, 0.095),
    _Limb("L Upper Arm", "LUpperArm", "upper_arm", "top", 1.0, 0.165),
    _Limb("R Upper Arm", "RUpperArm", "upper_arm", "top", 1.0, 0.165),
    _Limb("L Forearm Upper", "Left Forearm/LUpperForearm", "forearm", "skin", 1.17, 0.08),
    _Limb("L Forearm Lower", "Left Forearm/LLowerForearm", "forearm", "skin", 0.86, 0.08),
    _Limb("R Forearm Upper", "Right Forearm/RUpperForearm", "forearm", "skin", 1.17, 0.08),
    _Limb("R Forearm Lower", "Right Forearm/RLowerForearm", "forearm", "skin", 0.86, 0.08),
)  # fmt: skip
# Blocks that already exist in the model and are only recoloured.
_RECOLOUR = (
    ("Hips and Torso Inputs/Head", "skin"),
    ("Grip/LHand", "hand_left"),
    ("Grip/RHand", "hand_right"),
    ("Lower Body/L Thigh", "pants"),
    ("Lower Body/R Thigh", "pants"),
    ("Lower Body/L Shank", "pants"),
    ("Lower Body/R Shank", "pants"),
)
# Neck: no spec source for its width. Radius is layout; its length is the
# model's NeckLength, applied by MATLAB.
NECK_RADIUS_M = 0.052
NECK_BELOW_C7_M = 0.05


def _short(body: str) -> str:
    return body.rsplit("/", 1)[-1]


def _role_rgb(resolved: Any, library: Any, doc: Any) -> dict[str, list[float]]:
    """RGB of each role, read from the resolved meshes (the only colour source)."""
    out: dict[str, list[float]] = {}
    for role, (part, label) in _ROLE_SOURCE.items():
        names = {
            m.material_name
            for m in resolved.meshes
            if library.classify_body(m.body) == part and m.label.startswith(label)
        }
        if len(names) != 1:
            raise ValueError(
                f"role {role!r} needs exactly one {part}/{label} material, got "
                f"{sorted(names)}"
            )
        rgba = resolved.rgba(next(iter(names)))
        out[role] = [round(c, 6) for c in rgba[:3]]
    from src.shared.python.model_appearance.grip_pose import Hand

    materials = library.library_materials(doc)
    for hand in Hand:
        role = _HAND_ROLES[library.hand_side(hand, doc.handedness)]
        rgba = materials[library.hand_material_name_for(hand, doc)].rgba
        out[role] = [round(c, 6) for c in rgba[:3]]
    return out


def _find_body(spec: Mapping[str, Any], short: str) -> str:
    from src.shared.python.motion_matching.visual_skeleton import (
        derive_visual_skeleton,
    )

    names = {c.body for c in derive_visual_skeleton(spec).capsules}
    found = sorted(n for n in names if _short(n) == short)
    if not found:
        raise ValueError(f"spec has no body named {short!r}")
    return found[0]


def section_size_for(spec: Mapping[str, Any], short_body: str) -> Any:
    """Shared-spec trunk section of the body whose last path segment matches."""
    from src.shared.python.model_appearance.body_meshes import section_size

    return section_size(spec, _find_body(spec, short_body))


def _trunk_visuals(
    spec: Mapping[str, Any], rgb: Mapping[str, list[float]], thickness: float
) -> list[dict[str, Any]]:
    out = []
    for t in _TRUNK_LAYOUT:
        size = section_size_for(spec, t.spec_body)
        ml = size.radius_m * t.ml_frac * thickness
        ap = size.radius_m * size.aspect * t.ap_frac * thickness
        out.append(
            {
                "name": t.name,
                "parent": t.parent,
                "role": t.role,
                "rgb": rgb[t.role],
                "radii_m": [round(ml, 6), round(ap, 6), t.z_m],
                "offset_m": list(t.offset_m),
                "rotation_z_deg": t.rotation_z_deg,
                "sizing_source": size.source,
            }
        )
    return out


def _limb_visuals(
    rgb: Mapping[str, list[float]], library: Any, thickness: float
) -> list[dict[str, Any]]:
    out = []
    for limb in _LIMB_LAYOUT:
        clothed = limb.role != "skin"
        r = library.PART_RADIUS_M[limb.part] * limb.radial_scale
        r *= thickness if clothed else 1.0
        out.append(
            {
                "name": limb.name,
                "parent": limb.parent,
                "role": limb.role,
                "rgb": rgb[limb.role],
                "radii_m": [round(r, 6), round(r, 6), limb.z_m],
                "offset_m": [0.0, 0.0, 0.0],
                "rotation_z_deg": 0.0,
                "sizing_source": "library",
            }
        )
    return out


def build_payload(
    spec: Mapping[str, Any], doc: Any, spec_name: str = "spec"
) -> dict[str, Any]:
    """The versioned GS3DX appearance payload for ``spec`` and ``doc`` (pure)."""
    from src.shared.python.model_appearance import library
    from src.shared.python.model_appearance.body_meshes import resolve_appearance

    resolved = resolve_appearance(spec, doc)
    rgb = _role_rgb(resolved, library, doc)
    thickness = library.GARMENT_THICKNESS
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "spec": spec_name,
            "appearance": doc.name,
            "clothing": doc.clothing,
            "skin_tone": doc.skin_tone,
        },
        "colours": rgb,
        "visuals": _trunk_visuals(spec, rgb, thickness)
        + _limb_visuals(rgb, library, thickness),
        "recolour": [{"block": b, "rgb": rgb[r], "role": r} for b, r in _RECOLOUR],
        "neck": {
            "radius_m": NECK_RADIUS_M,
            "below_c7_m": NECK_BELOW_C7_M,
            "rgb": rgb["skin"],
        },
        "shoe_rgb": rgb["shoe"],
    }
    validate_payload(payload)
    return payload


def _check_rgb(rgb: Sequence[float], what: str) -> None:
    ok = len(rgb) == 3 and all(
        isinstance(c, (int, float)) and math.isfinite(c) and 0.0 <= c <= 1.0
        for c in rgb
    )
    if not ok:
        raise ValueError(f"{what}: rgb must be 3 floats in [0, 1], got {list(rgb)}")


def validate_payload(payload: Mapping[str, Any]) -> None:
    """Precondition check shared by the writer and the tests (DbC).

    Raises ``ValueError`` on an unknown schema version, a bad colour, a
    non-positive radius, or a trunk ellipsoid that is deeper than it is wide.
    """
    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"unknown schema_version {version!r}, want {SCHEMA_VERSION}")
    for key in ("colours", "visuals", "recolour", "neck", "shoe_rgb"):
        if key not in payload:
            raise ValueError(f"payload is missing {key!r}")
    for role in ROLES:
        _check_rgb(payload["colours"][role], f"colours.{role}")
    for v in payload["visuals"]:
        radii = v["radii_m"]
        if not all(math.isfinite(r) and r > 0 for r in radii):
            raise ValueError(f"{v['name']}: radii must be positive, got {radii}")
        _check_rgb(v["rgb"], v["name"])
        if v["name"] in {t.name for t in _TRUNK_LAYOUT} and not radii[0] > radii[1]:
            raise ValueError(f"{v['name']}: ML {radii[0]} must exceed AP {radii[1]}")
    for item in payload["recolour"]:
        _check_rgb(item["rgb"], item["block"])
    _check_rgb(payload["shoe_rgb"], "shoe_rgb")


def appearance_sha256(text: str) -> str:
    """SHA-256 hex of the appearance file text with CRLF folded to LF."""
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of an existing file."""
    if not path.is_file():
        raise ValueError(f"missing file for sha256: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read ``(width, height)`` from a PNG IHDR header, failing closed."""
    if not path.is_file():
        raise ValueError(f"missing PNG file: {path}")
    hdr = path.read_bytes()[:24]
    if len(hdr) < 24 or hdr[:8] != _PNG_SIG or hdr[12:16] != b"IHDR":
        raise ValueError(f"not a valid PNG header: {path}")
    w, h = struct.unpack(">II", hdr[16:24])
    if w <= 0 or h <= 0:
        raise ValueError(f"non-positive PNG dimensions {w}x{h}: {path}")
    return int(w), int(h)


def _assert_non_blank_png(path: Path) -> None:
    """Reject a solid-colour or blank PNG image."""
    from PIL import Image

    with Image.open(path) as img:
        extrema = [b.getextrema() for b in img.convert("RGB").split()]
    if all(lo == hi for lo, hi in extrema):
        raise ValueError(f"rendered PNG is blank (solid colour): {path}")


def compose_side_by_side(
    left_path: Path,
    right_path: Path,
    output_path: Path,
    left_label: str,
    right_label: str,
) -> tuple[int, int]:
    """Compose two PNG stills side by side with a header banner (DbC)."""
    for label, p in (("left", left_path), ("right", right_path)):
        if not p.is_file():
            raise ValueError(f"missing {label} PNG: {p}")
    for name, txt in (("left_label", left_label), ("right_label", right_label)):
        if not isinstance(txt, str) or not txt.strip():
            raise ValueError(f"{name} must be a non-empty string")
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(left_path) as lr, Image.open(right_path) as rr:
        left_img, right_img = lr.convert("RGB"), rr.convert("RGB")
        if right_img.height != left_img.height:
            w2 = max(1, round(right_img.width * left_img.height / right_img.height))
            right_img = right_img.resize(
                (w2, left_img.height), Image.Resampling.LANCZOS
            )
        total_w = left_img.width + _PANEL_GAP_PX + right_img.width
        total_h = _BANNER_HEIGHT_PX + left_img.height
        canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
        canvas.paste(left_img, (0, _BANNER_HEIGHT_PX))
        canvas.paste(right_img, (left_img.width + _PANEL_GAP_PX, _BANNER_HEIGHT_PX))
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default()
    draw.rectangle([(0, 0), (total_w, _BANNER_HEIGHT_PX - 1)], fill=(30, 36, 46))
    for x, lbl in (
        (16, left_label),
        (left_img.width + _PANEL_GAP_PX + 16, right_label),
    ):
        draw.text((x, 14), lbl.strip(), fill=(255, 255, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return total_w, total_h


def _check_positive_ratio(receipt: Mapping[str, Any], key: str) -> float:
    """Validate a trunk ML/AP ratio field is a finite real number > 1.0."""
    raw = receipt.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be a real number > 1.0, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val <= 1.0:
        raise ValueError(f"{key} must exceed 1.0 (ML > AP), got {val!r}")
    return val


def _resolve_under_root(repo_root: Path, rel: Any, label: str) -> Path:
    """Resolve a repository-relative path and prevent traversal outside root."""
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError(f"{label} must be a non-empty path string")
    root = repo_root.resolve()
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes repo root: {rel!r}") from exc
    if not target.is_file():
        raise ValueError(f"missing {label}: {rel}")
    return target


def _validate_render_view(item: Mapping[str, Any], repo_root: Path) -> None:
    """Validate one view entry of an R9c render receipt (DbC)."""
    sim = _resolve_under_root(repo_root, item.get("simscape_still"), "simscape_still")
    mj = _resolve_under_root(repo_root, item.get("mujoco_still"), "mujoco_still")
    cmp_p = _resolve_under_root(
        repo_root, item.get("comparison_still"), "comparison_still"
    )
    w, h = read_png_dimensions(sim)
    if item.get("width_px") != w or item.get("height_px") != h:
        raise ValueError(f"dimensions mismatch for {item.get('view')}: {w}x{h}")
    read_png_dimensions(mj)
    if read_png_dimensions(cmp_p)[0] <= w:
        raise ValueError(f"comparison still is not side-by-side wider than {w}px")
    for p, key in (
        (sim, "simscape_sha256"),
        (mj, "mujoco_sha256"),
        (cmp_p, "comparison_sha256"),
    ):
        if item.get(key) != file_sha256(p):
            raise ValueError(f"{key} mismatch for {item.get('view')}")
    _assert_non_blank_png(sim)
    _assert_non_blank_png(cmp_p)


def _validate_receipt_header(
    receipt: Mapping[str, Any], expected_schema: str, appearance_text: str
) -> None:
    """Validate common R2025b receipt header fields (DRY across receipt types)."""
    if not isinstance(receipt, Mapping):
        raise ValueError("receipt must be a mapping")
    if receipt.get("schema_version") != expected_schema:
        raise ValueError(
            f"unknown receipt schema {receipt.get('schema_version')!r}, "
            f"want {expected_schema}"
        )
    if receipt.get("matlab_release") != "2025b":
        raise ValueError(
            f"receipt release {receipt.get('matlab_release')!r}: acceptance needs R2025b"
        )
    if receipt.get("appearance_sha256") != appearance_sha256(appearance_text):
        raise ValueError("receipt is stale: appearance file changed since the run")


def validate_render_receipt(
    receipt: Mapping[str, Any], appearance_text: str, repo_root: Path = REPO_ROOT
) -> None:
    """Accept only an R2025b native-render receipt bound to this appearance (DbC)."""
    _validate_receipt_header(receipt, RENDER_RECEIPT_SCHEMA_VERSION, appearance_text)
    _check_positive_ratio(receipt, "chest_ml_over_ap")
    _check_positive_ratio(receipt, "pelvis_ml_over_ap")
    views = receipt.get("views")
    if not isinstance(views, list):
        raise ValueError("render receipt is missing 'views'")
    by_view = {v.get("view"): v for v in views if isinstance(v, Mapping)}
    for view in REQUIRED_RENDER_VIEWS:
        if view not in by_view:
            raise ValueError(f"render receipt is missing view {view!r}")
        if by_view[view].get("mujoco_label") != MUJOCO_STILL_LABEL:
            raise ValueError(f"{view} comparison was composed with another label")
        _validate_render_view(by_view[view], repo_root)


def compose_comparison_evidence(
    receipt_path: Path,
    repo_root: Path = REPO_ROOT,
    mujoco_dir: Path = DEFAULT_MUJOCO_DIR,
) -> dict[str, Any]:
    """Compose Simscape-vs-MuJoCo comparison PNGs and update the render receipt."""
    if not receipt_path.is_file():
        raise ValueError(f"missing render receipt: {receipt_path}")
    receipt: dict[str, Any] = json.loads(receipt_path.read_text(encoding="utf-8"))
    root = repo_root.resolve()
    for entry in receipt.get("views", []):
        view = entry["view"]
        sim = _resolve_under_root(root, entry["simscape_still"], "simscape_still")
        mj = mujoco_dir / f"r8_driver_{view}_address.png"
        if not mj.is_file():
            raise ValueError(f"missing MuJoCo reference still: {mj}")
        cmp_p = sim.parent / f"r9c_driver_simscape_vs_mujoco_{view}_address.png"
        tview = view.replace("_", " ").title()
        compose_side_by_side(
            sim,
            mj,
            cmp_p,
            f"Simscape GS3DX (R2025b, Shared Spec) - {tview}",
            f"{MUJOCO_STILL_LABEL} - {tview}",
        )
        entry.update(
            mujoco_still=mj.resolve().relative_to(root).as_posix(),
            mujoco_sha256=file_sha256(mj),
            mujoco_label=MUJOCO_STILL_LABEL,
            comparison_still=cmp_p.resolve().relative_to(root).as_posix(),
            comparison_sha256=file_sha256(cmp_p),
        )
    validate_render_receipt(
        receipt, DEFAULT_OUTPUT.read_bytes().decode("utf-8"), repo_root=root
    )
    receipt_path.write_bytes(render_json(receipt).encode("utf-8"))
    return receipt


def validate_receipt(receipt: Mapping[str, Any], appearance_text: str) -> None:
    """Accept only an R2025b receipt of every required case against this file (DbC).

    ``receipt`` is written by ``gs3dx_appearance_receipt.m``. Raises
    ``ValueError`` on an unknown schema, any release other than R2025b
    (AGENTS.md: R2026a is never acceptance), a hash that does not match
    ``appearance_text`` (the file was re-exported after the MATLAB run), or a
    required case that is missing, failed or incomplete.
    """
    _validate_receipt_header(receipt, RECEIPT_SCHEMA_VERSION, appearance_text)
    if "tests" not in receipt:
        raise ValueError("receipt is missing 'tests'")
    by_name = {t["name"]: t for t in receipt["tests"]}
    for name in REQUIRED_MATLAB_TESTS:
        case = by_name.get(name)
        if case is None:
            raise ValueError(f"receipt is missing MATLAB case {name!r}")
        if not case["passed"] or case["failed"] or case["incomplete"]:
            raise ValueError(f"MATLAB case {name!r} did not pass")


def render_json(payload: Mapping[str, Any]) -> str:
    """Deterministic text form (sorted by construction, LF, trailing newline)."""
    text = json.dumps(payload, indent=2)
    # Number arrays on one line, as prettier (a commit hook) formats them.
    text = re.sub(
        r"\[\s+([-0-9.e,\s]+?)\s+\]",
        lambda m: "[" + ", ".join(m.group(1).replace(",", " ").split()) + "]",
        text,
    )
    return text + "\n"


def export(
    spec_path: Path = DEFAULT_SPEC,
    appearance_path: Path = DEFAULT_APPEARANCE,
) -> dict[str, Any]:
    """Build the Simscape appearance payload from a spec and appearance file.

    Args:
        spec_path: JSON model spec; its repository-relative path names the
            payload source (bare filename when outside the repository).
        appearance_path: Engine-neutral appearance document.

    Returns:
        The payload dictionary produced by ``build_payload``.
    """
    from src.shared.python.model_appearance.schema import load_appearance

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    doc = load_appearance(appearance_path)
    try:
        name = Path(spec_path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        name = Path(spec_path).name
    return build_payload(spec, doc, name)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the appearance payload, or with ``--check`` verify it is fresh.

    Returns:
        0 on success; 1 when ``--check`` finds the committed file stale.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--appearance", type=Path, default=DEFAULT_APPEARANCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check", action="store_true", help="fail if the committed file is stale"
    )
    parser.add_argument(
        "--compose-comparison",
        type=Path,
        default=None,
        help="compose Simscape vs MuJoCo side-by-side stills for a render receipt",
    )
    args = parser.parse_args(argv)
    if args.compose_comparison is not None:
        compose_comparison_evidence(args.compose_comparison)
        return 0
    text = render_json(export(args.spec, args.appearance))
    if args.check:
        current = (
            args.output.read_bytes().decode("utf-8").replace("\r\n", "\n")
            if args.output.exists()
            else None
        )
        if current != text:
            print(f"{args.output} is stale: rerun without --check", file=sys.stderr)
            return 1
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
