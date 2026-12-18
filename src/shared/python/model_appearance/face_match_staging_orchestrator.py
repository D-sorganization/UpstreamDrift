"""Staging-only face-match pipeline orchestrator and appearance gate (#16719)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_F64 = NDArray[np.float64]
_I64 = NDArray[np.int64]
_ROOT = Path(__file__).resolve().parents[4]
_SLUG_RE = re.compile(r"^[a-z0-9_]+$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class FaceStagingContractError(ValueError):
    """Raised when a staging face-match DbC contract is violated."""


def _chk(cond: bool | np.bool_, msg: str) -> None:
    if not cond:
        raise FaceStagingContractError(msg)


@dataclass(frozen=True)
class StagingOrchestratorSettings:
    expected_nq: int
    max_vertex_delta_m: float
    max_morph_weight: float
    ridge_lambda: float
    physics_parity_atol: float
    skin_weight_sum_atol: float
    allowed_spdx_licenses: tuple[str, ...]
    allowed_normal_sources: tuple[str, ...]
    forbidden_repo_subdirs: tuple[str, ...]


@dataclass(frozen=True)
class PhotoQcVerdict:
    passed: bool
    sface_cosine: float
    landmark_rms_norm: float
    reason: str | None = None


@dataclass(frozen=True)
class CanonicalBasisFitInput:
    axes: str
    units: str
    v_base_m: _F64
    faces: _I64
    uvs: _F64
    skin_weights: _F64
    falloff_mask: _F64
    shape_basis_m: _F64
    observed_vertex_targets_m: _F64


@dataclass(frozen=True)
class PhysicsInvarianceSnapshot:
    nq: int
    body_mass_kg: _F64
    body_inertia_kgm2: _F64
    jnt_range_rad: _F64
    visual_geom_contype: _I64
    visual_geom_conaffinity: _I64


@dataclass(frozen=True)
class StagedTextureRef:
    rel_posix_path: str
    sha256: str
    byte_size: int
    color_space: str
    normal_source: str
    license_spdx: str


@dataclass(frozen=True)
class StagedFaceMatchResult:
    golfer_slug: str
    publication_tier: str
    used_fallback: bool
    fallback_reason: str | None
    v_fit_m: _F64
    morph_weights: _F64
    manifest_path: Path


_SETTINGS_KEYS = frozenset(
    {
        "allowed_normal_sources",
        "allowed_spdx_licenses",
        "expected_nq",
        "forbidden_repo_subdirs",
        "max_morph_weight",
        "max_vertex_delta_m",
        "physics_parity_atol",
        "ridge_lambda",
        "skin_weight_sum_atol",
    }
)


def _req_setting_f64(raw: object, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise FaceStagingContractError(f"{name} must be a number")
    val = float(raw)
    _chk(math.isfinite(val) and val > 0.0, f"{name} must be positive and finite")
    return val


def _req_setting_int(raw: object, name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise FaceStagingContractError(f"{name} must be an integer")
    _chk(raw > 0, f"{name} must be positive")
    return int(raw)


def _req_setting_str_tuple(raw: object, name: str) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise FaceStagingContractError(f"{name} must be a list of strings")
    items = tuple(raw)
    if not items or any(not isinstance(x, str) or not x for x in items):
        raise FaceStagingContractError(f"{name} must be a non-empty list of strings")
    return items


def load_staging_orchestrator_settings(
    config_path: Path,
) -> StagingOrchestratorSettings:
    """Load orchestrator settings from JSON, validating every field."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    _chk(isinstance(raw, dict), "settings must be a JSON object")
    keys = set(raw)
    _chk(
        keys == _SETTINGS_KEYS,
        f"unknown or missing keys: {sorted(keys ^ _SETTINGS_KEYS)}",
    )
    return StagingOrchestratorSettings(
        expected_nq=_req_setting_int(raw["expected_nq"], "expected_nq"),
        max_vertex_delta_m=_req_setting_f64(
            raw["max_vertex_delta_m"], "max_vertex_delta_m"
        ),
        max_morph_weight=_req_setting_f64(raw["max_morph_weight"], "max_morph_weight"),
        ridge_lambda=_req_setting_f64(raw["ridge_lambda"], "ridge_lambda"),
        physics_parity_atol=_req_setting_f64(
            raw["physics_parity_atol"], "physics_parity_atol"
        ),
        skin_weight_sum_atol=_req_setting_f64(
            raw["skin_weight_sum_atol"], "skin_weight_sum_atol"
        ),
        allowed_spdx_licenses=_req_setting_str_tuple(
            raw["allowed_spdx_licenses"], "allowed_spdx_licenses"
        ),
        allowed_normal_sources=_req_setting_str_tuple(
            raw["allowed_normal_sources"], "allowed_normal_sources"
        ),
        forbidden_repo_subdirs=_req_setting_str_tuple(
            raw["forbidden_repo_subdirs"], "forbidden_repo_subdirs"
        ),
    )


def _req_f64(raw: object, name: str, shape: tuple[int, ...] | None = None) -> _F64:
    arr = np.asarray(raw)
    has_bool = isinstance(raw, bool) or arr.dtype == np.bool_
    if not has_bool and arr.dtype == object:
        has_bool = any(isinstance(x, (bool, np.bool_)) for x in arr.ravel())
    if has_bool:
        raise TypeError(f"{name} must not be bool")
    out = np.asarray(raw, dtype=np.float64)
    _chk(bool(np.all(np.isfinite(out))), f"{name} must be finite")
    _chk(shape is None or out.shape == shape, f"{name} shape mismatch")
    return out


def _req_int(raw: object, name: str, ndim: int) -> _I64:
    arr = np.asarray(raw)
    is_bad = isinstance(raw, bool) or arr.dtype == np.bool_
    if is_bad or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must be integer")
    _chk(arr.ndim == ndim, f"{name} must be {ndim}D")
    return arr.astype(np.int64, copy=False)


def _validate_fit(
    fit: CanonicalBasisFitInput, s: StagingOrchestratorSettings
) -> tuple[_F64, _F64, _F64, _F64]:
    _chk(fit.axes == "z_up_rh" and fit.units == "SI_meters", "invalid axes/units")
    vb = _req_f64(fit.v_base_m, "v_base_m")
    _chk(vb.ndim == 2 and vb.shape[1] == 3 and vb.shape[0] >= 1, "v_base_m shape")
    n = vb.shape[0]
    vo = _req_f64(fit.observed_vertex_targets_m, "observed_targets", (n, 3))
    faces = _req_int(fit.faces, "faces", 2)
    _chk(faces.shape[1] == 3, "faces must have 3 columns")
    _chk(bool(np.all((faces >= 0) & (faces < n))), "faces index out of range")
    uvs = _req_f64(fit.uvs, "uvs", (n, 2))
    _chk(bool(np.all((uvs >= 0.0) & (uvs <= 1.0))), "uvs out of [0, 1]")
    w = _req_f64(fit.skin_weights, "skin_weights")
    w_ok = w.ndim == 2 and w.shape[0] == n and bool(np.all(w >= 0.0))
    _chk(w_ok and np.allclose(w.sum(1), 1.0, atol=s.skin_weight_sum_atol), "weights")
    m = _req_f64(fit.falloff_mask, "falloff_mask", (n,))
    _chk(bool(np.all((m >= 0.0) & (m <= 1.0)) and np.any(m == 0.0)), "falloff_mask")
    b = _req_f64(fit.shape_basis_m, "shape_basis_m")
    _chk(b.ndim == 2 and b.shape[0] == 3 * n and b.shape[1] >= 1, "shape_basis_m")
    return vb, vo, m, b


def solve_masked_canonical_delta(
    fit_input: CanonicalBasisFitInput, settings: StagingOrchestratorSettings
) -> tuple[_F64, _F64]:
    """Solve bounded ridge least-squares on masked canonical delta basis."""
    vb, vo, m, b = _validate_fit(fit_input, settings)
    bm, rm = b * np.repeat(m, 3)[:, None], ((vo - vb) * m[:, None]).reshape(-1)
    gram = bm.T @ bm
    scale = float(np.mean(np.diag(gram))) or 1.0
    lhs = gram + (settings.ridge_lambda * scale) * np.eye(b.shape[1])
    raw_b = np.linalg.solve(lhs, bm.T @ rm)
    beta = np.clip(raw_b, -settings.max_morph_weight, settings.max_morph_weight)
    delta = (b @ beta).reshape(vb.shape) * m[:, None]
    delta[m == 0.0] = 0.0
    norms = np.maximum(np.linalg.norm(delta, axis=1), 1e-30)
    delta *= np.minimum(1.0, settings.max_vertex_delta_m / norms)[:, None]
    _chk(bool(np.all(delta[m == 0.0] == 0.0)), "locked boundary delta != 0")
    return vb + delta, beta


def verify_appearance_only_parity(
    baseline: PhysicsInvarianceSnapshot,
    candidate: PhysicsInvarianceSnapshot,
    settings: StagingOrchestratorSettings,
) -> None:
    """Enforce nq == 52, mass/inertia/joint parity, and zero-contact geoms."""
    checked: dict[str, dict[str, _F64]] = {}
    for lbl, snap in (("baseline", baseline), ("candidate", candidate)):
        if isinstance(snap.nq, bool):
            raise TypeError(f"{lbl}.nq must not be bool")
        _chk(snap.nq == settings.expected_nq, f"{lbl}.nq != {settings.expected_nq}")
        mass = _req_f64(snap.body_mass_kg, f"{lbl}.body_mass_kg")
        _chk(mass.ndim == 1 and bool(np.all(mass > 0.0)), "body_mass_kg <= 0")
        iner = _req_f64(snap.body_inertia_kgm2, f"{lbl}.body_inertia_kgm2")
        _chk(iner.ndim == 2 and iner.shape[1] == 3 and bool(np.all(iner > 0)), "iner")
        si = np.sort(iner, axis=1)
        _chk(bool(np.all(si[:, 0] + si[:, 1] >= si[:, 2] - 1e-12)), "inertia tri")
        jnt = _req_f64(snap.jnt_range_rad, f"{lbl}.jnt_range_rad")
        for k in ("visual_geom_contype", "visual_geom_conaffinity"):
            arr = _req_int(getattr(snap, k), f"{lbl}.{k}", 1)
            _chk(bool(np.all(arr == 0)), "visual geom contact != 0")
        checked[lbl] = {
            "body_mass_kg": mass,
            "body_inertia_kgm2": iner,
            "jnt_range_rad": jnt,
        }
    atol = settings.physics_parity_atol
    for f in ("body_mass_kg", "body_inertia_kgm2", "jnt_range_rad"):
        ba, ca = checked["baseline"][f], checked["candidate"][f]
        _chk(ba.shape == ca.shape, f"{f} shape mismatch")
        _chk(bool(np.allclose(ba, ca, atol=atol, rtol=0.0)), f"{f} parity drift")


def write_staging_manifest(
    golfer_slug: str,
    staging_dir: Path,
    texture_ref: StagedTextureRef,
    settings: StagingOrchestratorSettings,
    used_fallback: bool,
    fallback_reason: str | None,
) -> Path:
    """Validate staging isolation and texture digests, then write MANIFEST.json."""
    _chk(bool(_SLUG_RE.match(golfer_slug)), "golfer_slug invalid")
    _chk(".." not in staging_dir.parts, "staging")
    res = staging_dir.resolve()
    for sub in settings.forbidden_repo_subdirs:
        root = (_ROOT / sub).resolve()
        _chk(res != root and root not in res.parents, "staging_dir inside repo")
    _chk(texture_ref.color_space == "linear", "color_space must be linear")
    _chk(texture_ref.normal_source in settings.allowed_normal_sources, "normal_source")
    _chk(texture_ref.license_spdx in settings.allowed_spdx_licenses, "license_spdx")
    rel = texture_ref.rel_posix_path
    _chk(bool(_HEX64_RE.match(texture_ref.sha256)) and ".." not in rel, "ref")
    _chk("\\" not in rel, "backslash in rel_posix_path")
    _chk("\x00" not in rel, "NUL in rel_posix_path")
    tp = (res / rel).resolve()
    _chk(res in tp.parents and tp.is_file(), "staged texture missing")
    data = tp.read_bytes()
    h = hashlib.sha256(data).hexdigest()
    _chk(len(data) == texture_ref.byte_size and h == texture_ref.sha256, "digest")
    doc = {
        "appearance_only": True,
        "fallback_reason": fallback_reason,
        "golfer_slug": golfer_slug,
        "nq": settings.expected_nq,
        "publication_tier": "staging_only",
        "schema_version": "necromatcher-face-staging/1",
        "texture": asdict(texture_ref),
        "used_fallback": used_fallback,
    }
    mp = res / "MANIFEST.json"
    mp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return mp


def _require_photo_qc_verdict(qc: PhotoQcVerdict) -> None:
    if not isinstance(qc.passed, (bool, np.bool_)):
        raise TypeError("photo_qc.passed must be bool")
    for name, val in (
        ("photo_qc.sface_cosine", qc.sface_cosine),
        ("photo_qc.landmark_rms_norm", qc.landmark_rms_norm),
    ):
        is_num = isinstance(val, (int, float, np.floating)) and not isinstance(
            val, (bool, np.bool_)
        )
        _chk(is_num, f"{name} must be a number")
        _chk(math.isfinite(float(val)), f"{name} must be finite")


def run_staged_face_match(
    golfer_slug: str,
    staging_dir: Path,
    photo_qc: PhotoQcVerdict,
    fit_input: CanonicalBasisFitInput,
    baseline_physics: PhysicsInvarianceSnapshot,
    candidate_physics: PhysicsInvarianceSnapshot,
    texture_ref: StagedTextureRef,
    settings: StagingOrchestratorSettings,
) -> StagedFaceMatchResult:
    """Run staging-only face-match pipeline with DbC physics and manifest gates."""
    verify_appearance_only_parity(baseline_physics, candidate_physics, settings)
    _require_photo_qc_verdict(photo_qc)
    used_fb = not photo_qc.passed
    fb_reason = (photo_qc.reason or "photo_qc_failed") if used_fb else None
    if not used_fb:
        v_fit, weights = solve_masked_canonical_delta(fit_input, settings)
    else:
        vb, _, _, basis = _validate_fit(fit_input, settings)
        v_fit = vb.copy()
        weights = np.zeros(basis.shape[1], dtype=np.float64)
    mp = write_staging_manifest(
        golfer_slug, staging_dir, texture_ref, settings, used_fb, fb_reason
    )
    return StagedFaceMatchResult(
        golfer_slug, "staging_only", used_fb, fb_reason, v_fit, weights, mp
    )
