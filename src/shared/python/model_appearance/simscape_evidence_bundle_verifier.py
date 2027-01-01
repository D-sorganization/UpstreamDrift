"""Fail-closed verifier for R9c Simscape GS3DX appearance evidence bundles."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_MATERIALS: tuple[str, ...] = (
    "skin",
    "shirt",
    "trousers",
    "shoes",
    "hair",
    "headwear",
)
REQUIRED_SEGMENTS: tuple[str, ...] = (
    "head",
    "neck",
    "thorax",
    "pelvis",
    "upper_arm_l",
    "upper_arm_r",
    "forearm_l",
    "forearm_r",
    "hand_l",
    "hand_r",
    "thigh_l",
    "thigh_r",
    "shank_l",
    "shank_r",
    "foot_l",
    "foot_r",
)
ALLOWED_CAPTURE_IDS: frozenset[str] = frozenset({"capture-A", "capture-B", "capture-O"})
SCHEMA_VERSION: str = "simscape-appearance/1"
MODEL_NQ: int = 52
FOOT_SYMMETRY_ATOL_M: float = 1.0e-9
MOI_TRIANGLE_SLACK_KGM2: float = 1.0e-12
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


class SimscapeEvidenceBundleError(ValueError):
    """Raised when an R2025b Simscape evidence bundle fails validation."""


def require(
    condition: bool,
    message: str,
    exc_type: type[Exception] = SimscapeEvidenceBundleError,
) -> None:
    """Enforce a precondition at runtime, including under python -O."""
    if not condition:
        raise exc_type(message)


def ensure(condition: bool, message: str) -> None:
    """Enforce a postcondition at runtime, including under python -O."""
    if not condition:
        raise SimscapeEvidenceBundleError(message)


def _settings_number(val: Any, name: str) -> float:
    """Return a settings field as a float, rejecting bools and non-numbers."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"BundleVerificationSettings.{name} must be a real number")
    try:
        fval = float(val)
    except OverflowError:
        raise SimscapeEvidenceBundleError(
            f"BundleVerificationSettings.{name} out of float64 range"
        ) from None
    require(math.isfinite(fval), f"BundleVerificationSettings.{name} !finite")
    return fval


def _settings_px(val: Any, name: str) -> int:
    """Return a pixel-count settings field, rejecting bools and floats."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"BundleVerificationSettings.{name} must be an int")
    require(val > 0, f"BundleVerificationSettings.{name} <= 0")
    return int(val)


#: Canonical R9c thresholds. Caller settings may tighten these but never widen them.
CANONICAL_MIN_TRUNK_ML_AP_RATIO = 1.15
CANONICAL_MIN_VIEWPORT_WIDTH_PX = 640
CANONICAL_MIN_VIEWPORT_HEIGHT_PX = 480
CANONICAL_SO3_ATOL = 1.0e-12
CANONICAL_INERTIA_ATOL = 1.0e-12
CANONICAL_MIN_PRESET_VISUAL_DIFF = 1.0e-3


@dataclass(frozen=True)
class BundleVerificationSettings:
    """Thresholds and tolerances for R2025b Simscape evidence verification."""

    min_trunk_ml_ap_ratio: float = CANONICAL_MIN_TRUNK_ML_AP_RATIO
    min_viewport_width_px: int = CANONICAL_MIN_VIEWPORT_WIDTH_PX
    min_viewport_height_px: int = CANONICAL_MIN_VIEWPORT_HEIGHT_PX
    so3_atol: float = CANONICAL_SO3_ATOL
    inertia_atol: float = CANONICAL_INERTIA_ATOL
    min_preset_visual_diff: float = CANONICAL_MIN_PRESET_VISUAL_DIFF

    def __post_init__(self) -> None:
        """Reject caller thresholds that would weaken the fail-closed gates."""
        ratio = _settings_number(self.min_trunk_ml_ap_ratio, "min_trunk_ml_ap_ratio")
        require(
            ratio >= CANONICAL_MIN_TRUNK_ML_AP_RATIO,
            f"min_trunk_ml_ap_ratio < canonical {CANONICAL_MIN_TRUNK_ML_AP_RATIO}",
        )
        so3 = _settings_number(self.so3_atol, "so3_atol")
        require(so3 > 0.0, "so3_atol <= 0")
        require(so3 <= CANONICAL_SO3_ATOL, f"so3_atol > canonical {CANONICAL_SO3_ATOL}")
        inertia = _settings_number(self.inertia_atol, "inertia_atol")
        require(inertia > 0.0, "inertia_atol <= 0")
        require(
            inertia <= CANONICAL_INERTIA_ATOL,
            f"inertia_atol > canonical {CANONICAL_INERTIA_ATOL}",
        )
        visual = _settings_number(self.min_preset_visual_diff, "min_preset_visual_diff")
        require(
            visual >= CANONICAL_MIN_PRESET_VISUAL_DIFF,
            f"min_preset_visual_diff < canonical {CANONICAL_MIN_PRESET_VISUAL_DIFF}",
        )
        width = _settings_px(self.min_viewport_width_px, "min_viewport_width_px")
        require(
            width >= CANONICAL_MIN_VIEWPORT_WIDTH_PX,
            f"min_viewport_width_px < canonical {CANONICAL_MIN_VIEWPORT_WIDTH_PX}",
        )
        height = _settings_px(self.min_viewport_height_px, "min_viewport_height_px")
        require(
            height >= CANONICAL_MIN_VIEWPORT_HEIGHT_PX,
            f"min_viewport_height_px < canonical {CANONICAL_MIN_VIEWPORT_HEIGHT_PX}",
        )


@dataclass(frozen=True)
class EvidenceBundleReport:
    """Summary report returned when an evidence bundle passes all contracts."""

    matlab_version: str
    capture_id: str
    verified_catalog_count: int
    viewport_px: tuple[int, int]
    thorax_ml_ap_ratio: float
    pelvis_ml_ap_ratio: float
    max_inertia_delta: float


def _flt(val: Any, lbl: str) -> float:
    require(isinstance(val, (int, float)) and not isinstance(val, bool), f"{lbl} !num")
    try:
        fval = float(val)
    except OverflowError:
        raise SimscapeEvidenceBundleError(f"{lbl} out of float64 range") from None
    require(math.isfinite(fval), f"{lbl} !finite")
    return fval


def _sint(val: Any, lbl: str) -> int:
    require(type(val) is int, f"{lbl} !int")
    return int(val)


def _as_dict(val: Any, lbl: str) -> dict[str, Any]:
    if not isinstance(val, dict):
        raise SimscapeEvidenceBundleError(f"{lbl} !dict")
    return val


def _vec(raw: Any, n: int, lbl: str) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) != n:
        raise SimscapeEvidenceBundleError(f"{lbl} len!={n}")
    return np.array([_flt(v, lbl) for v in raw], dtype=np.float64)


def _mat3(raw: Any, lbl: str) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) != 3:
        raise SimscapeEvidenceBundleError(f"{lbl} !3x3")
    return np.vstack([_vec(row, 3, lbl) for row in raw])


def _read_json(path: Path, lbl: str) -> dict[str, Any]:
    require(path.is_file(), f"Missing: {lbl}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SimscapeEvidenceBundleError(f"Bad JSON: {lbl}") from exc
    return _as_dict(data, lbl)


def compute_rotated_support_extents_m(
    semi_axes_m: np.ndarray, rot_matrix: np.ndarray, *, so3_atol: float = 1.0e-12
) -> np.ndarray:
    """Compute world-axis support half-extents for a rotated ellipsoid."""
    ok = isinstance(semi_axes_m, np.ndarray) and isinstance(rot_matrix, np.ndarray)
    require(ok, "semi_axes_m and rot_matrix must be numpy.ndarray", TypeError)
    ax = np.asarray(semi_axes_m, dtype=np.float64)
    rot = np.asarray(rot_matrix, dtype=np.float64)
    require(ax.shape == (3,) and bool(np.all(np.isfinite(ax))), "Bad semi_axes_m")
    require(bool(np.all(ax > 0.0)), "semi_axes_m <= 0")
    require(rot.shape == (3, 3) and bool(np.all(np.isfinite(rot))), "Bad rot_matrix")
    require(float(np.max(np.abs(rot.T @ rot - np.eye(3)))) <= so3_atol, "R^T R != I")
    require(abs(float(np.linalg.det(rot)) - 1.0) <= so3_atol, "det(R) != 1")
    ext = np.sqrt(np.sum((rot * ax[np.newaxis, :]) ** 2, axis=1))
    ensure(
        ext.shape == (3,)
        and bool(np.all(np.isfinite(ext)))
        and bool(np.all(ext > 0.0)),
        "Bad extents",
    )
    return ext


def read_verified_png_ihdr(
    bundle_dir: Path, rel_path: str, sha256: str, settings: BundleVerificationSettings
) -> tuple[int, int]:
    """Verify confined relative PNG path, SHA-256 digest, and IHDR viewport."""
    require(isinstance(rel_path, str) and bool(rel_path), "Empty PNG path")
    bad = (
        "\x00" in rel_path
        or rel_path.startswith("/")
        or "\\" in rel_path
        or ":" in rel_path
    )
    require(not bad and ".." not in rel_path.split("/"), f"Bad path: {rel_path!r}")
    h_ok = isinstance(sha256, str) and len(sha256) == 64
    require(h_ok and all(c in "0123456789abcdefABCDEF" for c in sha256), "Bad SHA")
    root = bundle_dir.resolve()
    target = (root / rel_path).resolve()
    require(target.is_relative_to(root) and target.is_file(), "PNG missing/escaped")
    raw = target.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha256.lower(), "PNG SHA mismatch")
    ok_h = len(raw) >= 24 and raw[:8] == _PNG_SIG and raw[12:16] == b"IHDR"
    require(ok_h, "Bad PNG header/IHDR")
    w, h = struct.unpack(">II", raw[16:24])
    ok_vp = w >= settings.min_viewport_width_px and h >= settings.min_viewport_height_px
    require(ok_vp, f"PNG viewport {w}x{h} < min")
    return int(w), int(h)


def _validate_receipt(
    bundle_dir: Path, cfg: BundleVerificationSettings
) -> tuple[str, str, int, tuple[int, int]]:
    items = _read_json(bundle_dir / "deferred_catalog.json", "catalog").get("items")
    if not isinstance(items, list) or not items:
        raise SimscapeEvidenceBundleError("deferred_catalog.items empty")
    ids: list[str] = []
    for idx, entry in enumerate(items):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("id"), str)
            or not entry["id"]
        ):
            raise SimscapeEvidenceBundleError(f"Bad catalog item {idx}")
        require(entry["id"] not in ids, f"Duplicate catalog id: {entry['id']}")
        ids.append(entry["id"])

    rec = _read_json(bundle_dir / "r2025b_receipt.json", "r2025b_receipt")
    require(rec.get("matlab_release") == "R2025b", "matlab_release != R2025b")
    m_ver = rec.get("matlab_version")
    require(isinstance(m_ver, str) and m_ver.startswith("25.2."), "ver != R2025b 25.2.")
    require(rec.get("suite_name") == "test_gs3dx_appearance", "Bad suite_name")
    cap = rec.get("capture_id")
    require(isinstance(cap, str) and cap in ALLOWED_CAPTURE_IDS, f"Bad capture: {cap}")
    require(_sint(rec.get("tests_total"), "tests_total") > 0, "tests_total <= 0")
    require(_sint(rec.get("tests_failed"), "tests_failed") == 0, "tests_failed != 0")
    require(_sint(rec.get("tests_incomplete"), "incomplete") == 0, "incomplete != 0")
    res = _as_dict(rec.get("catalog_resolutions"), "catalog_resolutions")
    for item_id in ids:
        require(res.get(item_id) == "VERIFIED_R2025B", f"Unverified: {item_id}")

    ss_png, ss_sha = (
        rec.get("simscape_render_png", ""),
        rec.get("simscape_render_sha256", ""),
    )
    mj_png, mj_sha = (
        rec.get("mujoco_render_png", ""),
        rec.get("mujoco_render_sha256", ""),
    )
    ss_px = read_verified_png_ihdr(bundle_dir, ss_png, ss_sha, cfg)
    mj_px = read_verified_png_ihdr(bundle_dir, mj_png, mj_sha, cfg)
    same_file = (bundle_dir / ss_png).resolve() == (bundle_dir / mj_png).resolve()
    require(not same_file, "Simscape and MuJoCo renders name the same PNG")
    require(
        ss_sha.lower() != mj_sha.lower(), "Simscape and MuJoCo renders are identical"
    )
    require(ss_px == mj_px, f"Viewport mismatch: {ss_px} vs {mj_px}")
    return str(m_ver), str(cap), len(ids), ss_px


def _validate_preset(
    preset: dict[str, Any], lbl: str, cfg: BundleVerificationSettings
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, tuple[float, np.ndarray, np.ndarray]],
    float,
    float,
]:
    require(
        preset.get("schema_version") == SCHEMA_VERSION, f"{lbl}: bad schema_version"
    )
    require(preset.get("coordinate_frame") == "z_up_rh", f"{lbl}: bad frame")

    require(preset.get("units") == "SI_meters", f"{lbl}: bad units")
    no_d = (
        preset.get("fallback_applied") is not True
        and preset.get("source") != "hardcoded_default"
    )
    require(no_d, f"{lbl}: default/fallback forbidden")
    raw_mats = _as_dict(preset.get("materials"), f"{lbl}.materials")
    mats: dict[str, np.ndarray] = {}
    for mat in REQUIRED_MATERIALS:
        require(mat in raw_mats, f"{lbl}: missing material '{mat}'")
        rgba = _vec(raw_mats[mat], 4, f"{lbl}.{mat}")
        require(bool(np.all((rgba >= 0.0) & (rgba <= 1.0))), f"{lbl}.{mat}: RGBA range")
        mats[mat] = rgba

    raw_segs = _as_dict(preset.get("segments"), f"{lbl}.segments")
    axes_map, ext_map = {}, {}
    for seg in REQUIRED_SEGMENTS:
        require(seg in raw_segs, f"{lbl}: missing segment '{seg}'")
        obj = _as_dict(raw_segs[seg], f"{lbl}.{seg}")
        ok_s = (
            obj.get("fallback_applied") is not True
            and obj.get("source") != "hardcoded_default"
        )
        require(ok_s, f"{lbl}.{seg}: default/fallback forbidden")
        s_arr = _vec(obj.get("semi_axes_m"), 3, f"{lbl}.{seg}.semi_axes_m")
        r_arr = _mat3(obj.get("rot_matrix"), f"{lbl}.{seg}.rot_matrix")
        axes_map[seg] = s_arr
        ext_map[seg] = compute_rotated_support_extents_m(
            s_arr, r_arr, so3_atol=cfg.so3_atol
        )

    th_r = float(ext_map["thorax"][1] / ext_map["thorax"][0])
    pe_r = float(ext_map["pelvis"][1] / ext_map["pelvis"][0])
    for t, r in (("thorax", th_r), ("pelvis", pe_r)):
        ok_ml = ext_map[t][1] > ext_map[t][0] and r >= cfg.min_trunk_ml_ap_ratio
        require(ok_ml, f"{lbl}: {t} fails ML > AP ({r:.4f})")
    for ft in ("foot_l", "foot_r"):
        ap, ml, si = ext_map[ft]
        require(ap > ml > si > 0.0, f"{lbl}.{ft}: e_AP > e_ML > e_SI > 0")
    require(
        float(np.max(np.abs(ext_map["foot_l"] - ext_map["foot_r"])))
        <= FOOT_SYMMETRY_ATOL_M,
        "Foot asym",
    )

    dyn = _as_dict(preset.get("dynamics"), f"{lbl}.dynamics")
    require(_sint(dyn.get("nq"), f"{lbl}.nq") == MODEL_NQ, "nq != 52")

    bodies = _as_dict(dyn.get("bodies"), f"{lbl}.bodies")
    dyn_map: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
    for seg in REQUIRED_SEGMENTS:
        require(seg in bodies, f"{lbl}: missing body '{seg}'")
        b = _as_dict(bodies[seg], f"{lbl}.{seg}")
        m = _flt(b.get("mass_kg"), f"{lbl}.{seg}.mass")
        require(m > 0.0, f"{lbl}.{seg}.mass <= 0")
        com = _vec(b.get("com_m"), 3, f"{lbl}.{seg}.com_m")
        moi = _mat3(b.get("moi_kgm2"), f"{lbl}.{seg}.moi_kgm2")
        require(float(np.max(np.abs(moi - moi.T))) <= cfg.inertia_atol, f"{seg}: !sym")
        sym = 0.5 * moi + 0.5 * moi.T
        require(bool(np.all(np.isfinite(sym))), f"{lbl}.{seg}: moi !finite")
        try:
            eigs = np.linalg.eigvalsh(sym)
        except np.linalg.LinAlgError as exc:
            raise SimscapeEvidenceBundleError(f"{lbl}.{seg}: moi eig fail") from exc
        require(
            bool(np.all(np.isfinite(eigs))) and bool(np.all(eigs > 0.0)),
            f"{lbl}.{seg}: moi !SPD",
        )
        require(
            float(eigs[0] + eigs[1]) >= float(eigs[2]) - MOI_TRIANGLE_SLACK_KGM2,
            f"{seg}: moi tri",
        )

        dyn_map[seg] = (m, com, moi)
    return mats, axes_map, dyn_map, th_r, pe_r


def verify_simscape_evidence_bundle(
    bundle_dir: Path, settings: BundleVerificationSettings | None = None
) -> EvidenceBundleReport:
    """Verify an on-disk R2025b Simscape GS3DX appearance evidence bundle."""
    require(isinstance(bundle_dir, Path), "bundle_dir must be pathlib.Path", TypeError)
    require(bundle_dir.is_dir(), f"bundle_dir missing: {bundle_dir}")
    ok_cfg = settings is None or isinstance(settings, BundleVerificationSettings)
    require(ok_cfg, "settings must be a BundleVerificationSettings", TypeError)
    cfg = settings if settings is not None else BundleVerificationSettings()

    m_ver, cap_id, cat_count, viewport_px = _validate_receipt(bundle_dir, cfg)
    mats_a, axes_a, dyn_a, th_a, pe_a = _validate_preset(
        _read_json(bundle_dir / "preset_a.json", "preset_a"), "preset_a", cfg
    )
    mats_b, axes_b, dyn_b, _, _ = _validate_preset(
        _read_json(bundle_dir / "preset_b.json", "preset_b"), "preset_b", cfg
    )

    rgb_d = max(
        float(np.max(np.abs(mats_a[m][:3] - mats_b[m][:3]))) for m in REQUIRED_MATERIALS
    )
    require(rgb_d >= cfg.min_preset_visual_diff, f"RGB diff < min: {rgb_d}")
    ax_d = max(float(np.max(np.abs(axes_a[s] - axes_b[s]))) for s in REQUIRED_SEGMENTS)
    require(ax_d >= cfg.min_preset_visual_diff, f"Axis diff < min: {ax_d}")

    max_d = 0.0
    for seg in REQUIRED_SEGMENTS:
        ma, ca, ia = dyn_a[seg]
        mb, cb, ib = dyn_b[seg]
        d = max(
            abs(ma - mb), float(np.max(np.abs(ca - cb))), float(np.max(np.abs(ia - ib)))
        )
        require(d <= cfg.inertia_atol, f"Cross-preset inertia drift on {seg}: {d}")
        max_d = max(max_d, d)

    ensure(cat_count > 0, "verified_catalog_count <= 0")
    ensure(max_d <= cfg.inertia_atol, "max_inertia_delta exceeded")
    return EvidenceBundleReport(
        matlab_version=m_ver,
        capture_id=cap_id,
        verified_catalog_count=cat_count,
        viewport_px=viewport_px,
        thorax_ml_ap_ratio=th_a,
        pelvis_ml_ap_ratio=pe_a,
        max_inertia_delta=max_d,
    )
