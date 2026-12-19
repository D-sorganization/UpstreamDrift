"""Staging-only face-match pipeline orchestrator and appearance gate (#16719)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

import numpy as np
from numpy.typing import NDArray

_F64 = NDArray[np.float64]
_I64 = NDArray[np.int64]
_ROOT = Path(__file__).resolve().parents[4]
_SLUG_RE = re.compile(r"^[a-z0-9_]+$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_NAME = "MANIFEST.json"
_TMP_NAME = f".{_MANIFEST_NAME}.tmp"


class FaceStagingContractError(ValueError):
    """Raised when a staging face-match DbC contract is violated."""


class FaceStagingTypeError(FaceStagingContractError, TypeError):
    """Raised when a staging face-match type contract (e.g. bool/int) is violated."""


def _chk(cond: bool | np.bool_, msg: str) -> None:
    if not cond:
        raise FaceStagingContractError(msg)


def _check_type(raw: object, kind: type | tuple[type, ...], name: str) -> None:
    if not isinstance(raw, kind):
        raise FaceStagingContractError(f"{name} has the wrong type")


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

    def __post_init__(self) -> None:
        _chk(
            type(self.expected_nq) is int and self.expected_nq > 0,
            "expected_nq must be a positive int",
        )
        for fname in (
            "max_vertex_delta_m",
            "max_morph_weight",
            "ridge_lambda",
            "physics_parity_atol",
            "skin_weight_sum_atol",
        ):
            object.__setattr__(self, fname, _pos_float(getattr(self, fname), fname))
        for fname in (
            "allowed_spdx_licenses",
            "allowed_normal_sources",
            "forbidden_repo_subdirs",
        ):
            raw = getattr(self, fname)
            _chk(
                isinstance(raw, tuple)
                and len(raw) > 0
                and all(isinstance(x, str) and x for x in raw),
                f"{fname} must be a non-empty tuple of non-empty str",
            )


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


def load_staging_orchestrator_settings(
    config_path: Path | str,
) -> StagingOrchestratorSettings:
    """Load orchestrator settings from JSON, validating every field fail-closed."""
    _check_type(config_path, (Path, str), "config_path")
    try:
        r = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FaceStagingContractError(f"settings unreadable: {exc}") from exc
    _chk(isinstance(r, dict), "settings must be a JSON object")
    _chk(set(r) == set(_SETTINGS_FIELDS), f"settings keys must be {_SETTINGS_FIELDS}")
    nq = r["expected_nq"]
    _chk(type(nq) is int and nq > 0, "expected_nq must be a positive int")
    pos = {k: _pos_float(r[k], k) for k in _SETTINGS_FIELDS[1:6]}
    strs = {k: _str_tuple(r[k], k) for k in _SETTINGS_FIELDS[6:]}
    return StagingOrchestratorSettings(
        expected_nq=nq,
        max_vertex_delta_m=pos["max_vertex_delta_m"],
        max_morph_weight=pos["max_morph_weight"],
        ridge_lambda=pos["ridge_lambda"],
        physics_parity_atol=pos["physics_parity_atol"],
        skin_weight_sum_atol=pos["skin_weight_sum_atol"],
        allowed_spdx_licenses=strs["allowed_spdx_licenses"],
        allowed_normal_sources=strs["allowed_normal_sources"],
        forbidden_repo_subdirs=strs["forbidden_repo_subdirs"],
    )


_SETTINGS_FIELDS = (
    "expected_nq",
    "max_vertex_delta_m",
    "max_morph_weight",
    "ridge_lambda",
    "physics_parity_atol",
    "skin_weight_sum_atol",
    "allowed_spdx_licenses",
    "allowed_normal_sources",
    "forbidden_repo_subdirs",
)


_REAL_T = (int, float, np.integer, np.floating)


def _to_float(raw: int | float | np.integer | np.floating, name: str) -> float:
    try:
        return float(raw)
    except OverflowError as exc:
        raise FaceStagingContractError(f"{name} outside float range") from exc


def _finite_real(raw: object, name: str = "value") -> bool:
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, _REAL_T):
        return False
    return math.isfinite(_to_float(raw, name))


def _pos_float(raw: object, name: str) -> float:
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, _REAL_T):
        raise FaceStagingContractError(f"{name} must be a non-bool real")
    val = _to_float(raw, name)
    _chk(math.isfinite(val) and val > 0.0, f"{name} must be finite and > 0")
    return val


def _str_tuple(raw: object, name: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise FaceStagingContractError(f"{name} must be a non-empty list")
    out = tuple(x for x in raw if isinstance(x, str) and x)
    _chk(len(out) == len(raw), f"{name} entries must be non-empty str")
    return out


def _req_f64(raw: object, name: str, shape: tuple[int, ...] | None = None) -> _F64:
    try:
        arr = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise FaceStagingContractError(f"{name} is not a numeric array") from exc
    has_obj_bool = arr.dtype == object and any(
        isinstance(x, (bool, np.bool_)) for x in arr.ravel()
    )
    if isinstance(raw, bool) or arr.dtype == np.bool_ or has_obj_bool:
        raise FaceStagingTypeError(f"{name} must not be bool")
    has_obj_complex = arr.dtype == object and any(
        isinstance(x, (complex, np.complexfloating)) for x in arr.ravel()
    )
    if np.iscomplexobj(arr) or has_obj_complex:
        raise FaceStagingContractError(f"{name} must be real, not complex")
    try:
        out = np.asarray(raw, dtype=np.float64)
    except OverflowError as exc:
        raise FaceStagingContractError(f"{name} outside float range") from exc
    except (TypeError, ValueError) as exc:
        raise FaceStagingContractError(f"{name} is not a numeric array") from exc
    _chk(bool(np.all(np.isfinite(out))), f"{name} must be finite")
    _chk(shape is None or out.shape == shape, f"{name} shape mismatch")
    return out


def _req_int(raw: object, name: str, ndim: int) -> _I64:
    try:
        arr = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise FaceStagingContractError(f"{name} is not an integer array") from exc
    is_bad = isinstance(raw, bool) or arr.dtype == np.bool_
    if is_bad or not np.issubdtype(arr.dtype, np.integer):
        raise FaceStagingTypeError(f"{name} must be integer")
    _chk(arr.ndim == ndim, f"{name} must be {ndim}D")
    return arr.astype(np.int64, copy=False)


def _validate_fit(
    fit: CanonicalBasisFitInput, s: StagingOrchestratorSettings
) -> tuple[_F64, _F64, _F64, _F64]:
    _chk(
        isinstance(fit.axes, str)
        and isinstance(fit.units, str)
        and fit.axes == "z_up_rh"
        and fit.units == "SI_meters",
        "invalid axes/units",
    )
    vb = _req_f64(fit.v_base_m, "v_base_m")
    _chk(vb.ndim == 2 and vb.shape[1] == 3 and vb.shape[0] >= 1, "v_base_m shape")
    n = vb.shape[0]
    vo = _req_f64(fit.observed_vertex_targets_m, "observed_targets", (n, 3))
    faces = _req_int(fit.faces, "faces", 2)
    ok_f = faces.shape[0] >= 1 and faces.shape[1] == 3
    _chk(ok_f and bool(np.all((faces >= 0) & (faces < n))), "faces topology invalid")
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
    _check_type(fit_input, CanonicalBasisFitInput, "fit_input")
    _check_type(settings, StagingOrchestratorSettings, "settings")
    vb, vo, m, b = _validate_fit(fit_input, settings)
    bm, rm = b * np.repeat(m, 3)[:, None], ((vo - vb) * m[:, None]).reshape(-1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        gram = bm.T @ bm
        _chk(bool(np.all(np.isfinite(gram))), "non-finite normal equations")
        scale = float(np.mean(np.diag(gram))) or 1.0
        lhs = gram + (settings.ridge_lambda * scale) * np.eye(b.shape[1])
        try:
            raw_b = np.linalg.solve(lhs, bm.T @ rm)
        except np.linalg.LinAlgError as exc:
            raise FaceStagingContractError("non-finite or singular solve") from exc
        _chk(bool(np.all(np.isfinite(raw_b))), "non-finite morph weights")
        beta = np.clip(raw_b, -settings.max_morph_weight, settings.max_morph_weight)
        delta = (b @ beta).reshape(vb.shape) * m[:, None]
        delta[m == 0.0] = 0.0
        norms = np.maximum(np.linalg.norm(delta, axis=1), 1e-30)
        delta *= np.minimum(1.0, settings.max_vertex_delta_m / norms)[:, None]
        v_fit = vb + delta
    _chk(bool(np.all(delta[m == 0.0] == 0.0)), "locked boundary delta != 0")
    _chk(
        bool(np.all(np.isfinite(v_fit)) and np.all(np.isfinite(beta))),
        "non-finite fit",
    )
    return v_fit, beta


def verify_appearance_only_parity(
    baseline: PhysicsInvarianceSnapshot,
    candidate: PhysicsInvarianceSnapshot,
    settings: StagingOrchestratorSettings,
) -> None:
    """Enforce nq == 52, mass/inertia/joint parity, and zero-contact geoms."""
    _check_type(baseline, PhysicsInvarianceSnapshot, "baseline")
    _check_type(candidate, PhysicsInvarianceSnapshot, "candidate")
    _check_type(settings, StagingOrchestratorSettings, "settings")
    checked: list[dict[str, _F64]] = []
    for lbl, snap in (("baseline", baseline), ("candidate", candidate)):
        if isinstance(snap.nq, bool):
            raise FaceStagingTypeError(f"{lbl}.nq must not be bool")
        if not isinstance(snap.nq, (int, np.integer)):
            raise FaceStagingContractError(f"{lbl}.nq has the wrong type")
        _chk(snap.nq == settings.expected_nq, f"{lbl}.nq != {settings.expected_nq}")
        mass = _req_f64(snap.body_mass_kg, f"{lbl}.body_mass_kg")
        _chk(mass.ndim == 1 and bool(np.all(mass > 0.0)), "body_mass_kg <= 0")
        iner = _req_f64(snap.body_inertia_kgm2, f"{lbl}.body_inertia_kgm2")
        _chk(iner.ndim == 2 and iner.shape[1] == 3 and bool(np.all(iner > 0)), "iner")
        si = np.sort(iner, axis=1)
        tri_tol = 1e-12 * np.maximum(1.0, np.abs(si[:, 2]))
        _chk(bool(np.all(si[:, 0] + si[:, 1] >= si[:, 2] - tri_tol)), "inertia tri")
        jr = _req_f64(snap.jnt_range_rad, f"{lbl}.jnt_range_rad")
        checked.append(
            {"body_mass_kg": mass, "body_inertia_kgm2": iner, "jnt_range_rad": jr}
        )
        for k in ("visual_geom_contype", "visual_geom_conaffinity"):
            arr = _req_int(getattr(snap, k), f"{lbl}.{k}", 1)
            _chk(bool(np.all(arr == 0)), "visual geom contact != 0")
    atol = settings.physics_parity_atol
    for f in ("body_mass_kg", "body_inertia_kgm2", "jnt_range_rad"):
        ba, ca = checked[0][f], checked[1][f]
        _chk(ba.shape == ca.shape and np.allclose(ba, ca, atol=atol, rtol=0.0), f)


def _check_rel_posix_path(rel: str) -> None:
    """Require a relative POSIX path with no empty, '.' or '..' parts.

    The path must not name the manifest nor its atomic-write temp file, either of
    which the writer would overwrite and lose.
    """
    _chk("\\" not in rel, "backslash in rel_posix_path")
    _chk("\x00" not in rel, "NUL in rel_posix_path")
    _chk(
        not rel.startswith("/") and not PureWindowsPath(rel).drive,
        "rel_posix_path absolute",
    )
    parts = rel.split("/")
    _chk(all(p not in ("", ".", "..") for p in parts), "rel_posix_path has bad parts")
    _chk(
        not (len(parts) == 1 and parts[0].casefold() == _MANIFEST_NAME.casefold()),
        "rel_posix_path must not name the manifest",
    )
    _chk(
        not (len(parts) == 1 and parts[0].casefold() == _TMP_NAME.casefold()),
        "rel_posix_path must not name the manifest temp file",
    )


def write_staging_manifest(
    golfer_slug: str,
    staging_dir: Path,
    texture_ref: StagedTextureRef,
    settings: StagingOrchestratorSettings,
    used_fallback: bool,
    fallback_reason: str | None,
) -> Path:
    """Validate staging isolation and texture digests, then write MANIFEST.json.

    Any ``staging_dir`` that resolves (symlinks included) inside the repository
    root is refused. ``used_fallback`` must be exactly ``bool``; ``fallback_reason``
    is a non-empty ``str`` when it is ``True`` and ``None`` otherwise.
    """
    _check_type(golfer_slug, str, "golfer_slug")
    _check_type(staging_dir, Path, "staging_dir")
    _check_type(texture_ref, StagedTextureRef, "texture_ref")
    _check_type(settings, StagingOrchestratorSettings, "settings")
    _check_type(texture_ref.rel_posix_path, str, "texture_ref.rel_posix_path")
    _check_type(texture_ref.sha256, str, "texture_ref.sha256")
    _check_type(texture_ref.color_space, str, "texture_ref.color_space")
    _check_type(texture_ref.normal_source, str, "texture_ref.normal_source")
    _check_type(texture_ref.license_spdx, str, "texture_ref.license_spdx")
    _chk(type(texture_ref.byte_size) is int, "texture_ref.byte_size has the wrong type")
    _chk(type(used_fallback) is bool, "used_fallback must be a bool")
    if used_fallback:
        _chk(
            isinstance(fallback_reason, str) and bool(fallback_reason.strip()),
            "fallback_reason must be a non-empty str when used_fallback is True",
        )
    else:
        _chk(fallback_reason is None, "fallback_reason must be None without fallback")
    _chk(bool(_SLUG_RE.fullmatch(golfer_slug)), "golfer_slug invalid")
    _chk(".." not in staging_dir.parts, "staging")
    res = staging_dir.resolve()
    try:
        res.relative_to(_ROOT.resolve())
    except ValueError:
        pass
    else:
        raise FaceStagingContractError("staging_dir inside repo")
    for sub in settings.forbidden_repo_subdirs:
        root = (_ROOT / sub).resolve()
        _chk(res != root and root not in res.parents, "staging_dir inside repo")
    _chk(texture_ref.color_space == "linear", "color_space must be linear")
    _chk(texture_ref.normal_source in settings.allowed_normal_sources, "normal_source")
    _chk(texture_ref.license_spdx in settings.allowed_spdx_licenses, "license_spdx")
    rel = texture_ref.rel_posix_path
    _chk(bool(_HEX64_RE.fullmatch(texture_ref.sha256)), "ref")
    _check_rel_posix_path(rel)
    mp = res / _MANIFEST_NAME
    tmp = res / _TMP_NAME
    tp = (res / rel).resolve()
    _chk(res in tp.parents and tp.is_file(), "staged texture missing")
    _chk(tp != mp.resolve(), "staged texture must not be the manifest")
    _chk(tp != tmp.resolve(), "staged texture must not be the manifest temp file")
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
    tmp = res / _TMP_NAME
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, mp)
    return mp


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
    _check_type(golfer_slug, str, "golfer_slug")
    _check_type(staging_dir, Path, "staging_dir")
    _check_type(fit_input, CanonicalBasisFitInput, "fit_input")
    _check_type(texture_ref, StagedTextureRef, "texture_ref")
    _check_type(settings, StagingOrchestratorSettings, "settings")
    verify_appearance_only_parity(baseline_physics, candidate_physics, settings)
    _chk(isinstance(photo_qc, PhotoQcVerdict), "photo_qc must be PhotoQcVerdict")
    _chk(isinstance(photo_qc.passed, (bool, np.bool_)), "photo_qc.passed must be bool")
    scores = (photo_qc.sface_cosine, photo_qc.landmark_rms_norm)
    _chk(
        all(_finite_real(x, "photo_qc score") for x in scores),
        "photo_qc scores must be finite",
    )
    _chk(photo_qc.reason is None or isinstance(photo_qc.reason, str), "photo_qc.reason")
    used_fb = not bool(photo_qc.passed)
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
