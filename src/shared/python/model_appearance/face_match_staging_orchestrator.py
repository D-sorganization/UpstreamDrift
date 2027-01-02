"""Staging-only photo-to-3D face-match orchestrator (#16719 NecroMatcher Phase 1).

One call gates a pre-computed likeness verdict, fits the canonical head's masked
shape basis, checks the appearance-only physics build and seals a MANIFEST.json
inside an untracked staging directory. The basis, landmark targets and texture
arrive pre-computed, so this module is pure NumPy float64, imports no face-model
framework or GPL/AGPL code and runs offline.

Every contract is an explicit raise, so ``python -O`` changes nothing: a bool
raises TypeError before any coercion; NaN/Inf, a drifted frame or unit, a
non-appearance physics build, a luminance-derived normal map or a staging path
inside the tracked tree raise :class:`FaceStagingContractError`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

MANIFEST_SCHEMA = "necromatcher-face-staging/1"
PUBLICATION_TIER = "staging_only"
MANIFEST_NAME = "MANIFEST.json"
REPO_ROOT = Path(__file__).resolve().parents[4]
_SLUG = re.compile(r"^[a-z0-9_]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TRIANGLE_SLACK = 1e-12


class FaceStagingContractError(ValueError):
    """A staging contract is violated; nothing has been written or published."""


def _real(value: object, name: str) -> float:
    """A finite real scalar; bools are rejected rather than coerced."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise FaceStagingContractError(f"{name} must be finite")
    return out


def _fits(out: NDArray[Any], shape: tuple[int, ...]) -> bool:
    """Shape match where a ``-1`` entry admits any size on that axis."""
    return out.ndim == len(shape) and all(
        want < 0 or want == got for want, got in zip(shape, out.shape, strict=True)
    )


def _float_array(
    raw: object, name: str, shape: tuple[int, ...] | None = None
) -> NDArray[np.float64]:
    """The one DRY numeric guard: bool, non-numeric, NaN and Inf fail here."""
    probe = np.asarray(raw)
    if (
        isinstance(raw, bool)
        or probe.dtype == np.bool_
        or not np.issubdtype(probe.dtype, np.number)
        or np.issubdtype(probe.dtype, np.complexfloating)
    ):
        raise TypeError(f"{name} must be a real numeric array, got {probe.dtype}")
    out = np.array(raw, dtype=np.float64)
    if shape is not None and not _fits(out, shape):
        raise FaceStagingContractError(
            f"{name} must have shape {shape}, got {out.shape}"
        )
    if not np.isfinite(out).all():
        raise FaceStagingContractError(f"{name} must be finite (no NaN or Inf)")
    return out


def _int_array(raw: object, name: str, shape: tuple[int, ...]) -> NDArray[np.int64]:
    """An integer array of ``shape``; bools and floats are rejected."""
    probe = np.asarray(raw)
    if (
        isinstance(raw, bool)
        or probe.dtype == np.bool_
        or not np.issubdtype(probe.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be an integer array, got {probe.dtype}")
    out = probe.astype(np.int64)
    if not _fits(out, shape):
        raise FaceStagingContractError(
            f"{name} must have shape {shape}, got {out.shape}"
        )
    return out


def _normalised(owner: object, values: dict[str, NDArray[Any]]) -> None:
    """Store the guarded float64 copies on a frozen dataclass."""
    for name, value in values.items():
        object.__setattr__(owner, name, value)


@dataclass(frozen=True)
class StagingOrchestratorSettings:
    """Validated ``face_match_staging_orchestrator_16719.json`` bounds."""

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
        if (
            isinstance(self.expected_nq, bool)
            or not isinstance(self.expected_nq, int)
            or self.expected_nq <= 0
        ):
            raise FaceStagingContractError("expected_nq must be a positive integer")
        for name in (
            "max_vertex_delta_m",
            "max_morph_weight",
            "physics_parity_atol",
            "skin_weight_sum_atol",
        ):
            if _real(getattr(self, name), name) <= 0.0:
                raise FaceStagingContractError(f"{name} must be positive")
        if _real(self.ridge_lambda, "ridge_lambda") < 0.0:
            raise FaceStagingContractError("ridge_lambda must be non-negative")
        for name in (
            "allowed_spdx_licenses",
            "allowed_normal_sources",
            "forbidden_repo_subdirs",
        ):
            values = tuple(getattr(self, name))
            if not values or not all(isinstance(v, str) and v for v in values):
                raise FaceStagingContractError(f"{name} must hold non-empty strings")
            object.__setattr__(self, name, values)


def load_staging_orchestrator_settings(
    path: Path | str,
) -> StagingOrchestratorSettings:
    """Read the settings file; ``KeyError`` names a missing key, else validated."""
    raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return StagingOrchestratorSettings(
        expected_nq=raw["expected_nq"],
        max_vertex_delta_m=raw["max_vertex_delta_m"],
        max_morph_weight=raw["max_morph_weight"],
        ridge_lambda=raw["ridge_lambda"],
        physics_parity_atol=raw["physics_parity_atol"],
        skin_weight_sum_atol=raw["skin_weight_sum_atol"],
        allowed_spdx_licenses=tuple(raw["allowed_spdx_licenses"]),
        allowed_normal_sources=tuple(raw["allowed_normal_sources"]),
        forbidden_repo_subdirs=tuple(raw["forbidden_repo_subdirs"]),
    )


@dataclass(frozen=True)
class PhotoQcVerdict:
    """The pre-computed likeness verdict on the photos feeding one identity fit."""

    passed: bool
    sface_cosine: float
    landmark_rms_norm: float
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise FaceStagingContractError("photo_qc passed must be a bool")
        if not -1.0 <= _real(self.sface_cosine, "photo_qc sface_cosine") <= 1.0:
            raise FaceStagingContractError("photo_qc sface_cosine must be in [-1, 1]")
        if _real(self.landmark_rms_norm, "photo_qc landmark_rms_norm") < 0.0:
            raise FaceStagingContractError("photo_qc landmark_rms_norm must be >= 0")
        if self.reason is not None and not isinstance(self.reason, str):
            raise FaceStagingContractError("photo_qc reason must be a string or None")
        if not self.passed and not self.reason:
            raise FaceStagingContractError("a failed photo_qc must name its reason")


@dataclass(frozen=True)
class CanonicalBasisFitInput:
    """One masked canonical-head fit problem: SI metres, z-up right-handed.

    ``shape_basis_m`` is ``(3N, K)`` row-major per vertex; a zero ``falloff_mask``
    authority locks the hairline, ears and neck ring at exactly zero displacement.
    """

    axes: str
    units: str
    v_base_m: NDArray[np.float64]
    faces: NDArray[np.int64]
    uvs: NDArray[np.float64]
    skin_weights: NDArray[np.float64]
    falloff_mask: NDArray[np.float64]
    shape_basis_m: NDArray[np.float64]
    observed_vertex_targets_m: NDArray[np.float64]

    def __post_init__(self) -> None:
        if (self.axes, self.units) != ("z_up_rh", "SI_meters"):
            raise FaceStagingContractError(
                f"fit frame must be z_up_rh in SI_meters, got {self.axes!r}/{self.units!r}"
            )
        base = _float_array(self.v_base_m, "v_base_m", (-1, 3))
        count = len(base)
        if count < 1:
            raise FaceStagingContractError("v_base_m needs at least one vertex")
        face = _int_array(self.faces, "faces", (-1, 3))
        if len(face) < 1 or face.min() < 0 or face.max() >= count:
            raise FaceStagingContractError("faces must index v_base_m vertices")
        values = {
            "v_base_m": base,
            "uvs": _float_array(self.uvs, "uvs", (count, 2)),
            "skin_weights": _float_array(
                self.skin_weights, "skin_weights", (count, -1)
            ),
            "falloff_mask": _float_array(self.falloff_mask, "falloff_mask", (count,)),
            "shape_basis_m": _float_array(
                self.shape_basis_m, "shape_basis_m", (3 * count, -1)
            ),
            "observed_vertex_targets_m": _float_array(
                self.observed_vertex_targets_m, "observed_vertex_targets_m", (count, 3)
            ),
        }
        mask = values["falloff_mask"]
        if (values["uvs"] < 0.0).any() or (values["uvs"] > 1.0).any():
            raise FaceStagingContractError("uvs must lie in [0, 1]")
        if values["skin_weights"].shape[1] < 1 or (values["skin_weights"] < 0.0).any():
            raise FaceStagingContractError("skin_weights must be non-negative (N, W)")
        if (mask < 0.0).any() or (mask > 1.0).any():
            raise FaceStagingContractError("falloff_mask must lie in [0, 1]")
        if not bool((mask == 0.0).any()):
            raise FaceStagingContractError(
                "falloff_mask needs a locked boundary vertex"
            )
        if values["shape_basis_m"].shape[1] < 1:
            raise FaceStagingContractError("shape_basis_m needs at least one column")
        if np.any(values["shape_basis_m"].reshape(count, 3, -1)[mask == 0.0]):
            raise FaceStagingContractError("a basis column moves a locked vertex")
        _normalised(self, {**values, "faces": face})


@dataclass(frozen=True)
class PhysicsInvarianceSnapshot:
    """Appearance-only physics read-back: qpos width, masses, inertia, joints, geoms."""

    nq: int
    body_mass_kg: NDArray[np.float64]
    body_inertia_kgm2: NDArray[np.float64]
    jnt_range_rad: NDArray[np.float64]
    visual_geom_contype: NDArray[np.int64]
    visual_geom_conaffinity: NDArray[np.int64]

    def __post_init__(self) -> None:
        if isinstance(self.nq, bool) or not isinstance(self.nq, int) or self.nq <= 0:
            raise FaceStagingContractError(
                f"physics nq must be positive, got {self.nq!r}"
            )
        mass = _float_array(self.body_mass_kg, "body_mass_kg", (-1,))
        contype = _int_array(self.visual_geom_contype, "visual_geom_contype", (-1,))
        _normalised(
            self,
            {
                "body_mass_kg": mass,
                "body_inertia_kgm2": _float_array(
                    self.body_inertia_kgm2, "body_inertia_kgm2", (len(mass), 3)
                ),
                "jnt_range_rad": _float_array(
                    self.jnt_range_rad, "jnt_range_rad", (-1, 2)
                ),
                "visual_geom_contype": contype,
                "visual_geom_conaffinity": _int_array(
                    self.visual_geom_conaffinity,
                    "visual_geom_conaffinity",
                    (len(contype),),
                ),
            },
        )


@dataclass(frozen=True)
class StagedTextureRef:
    """One staged texture payload sealed by digest, byte size, colour space, licence."""

    rel_posix_path: str
    sha256: str
    byte_size: int
    color_space: str
    normal_source: str
    license_spdx: str

    def __post_init__(self) -> None:
        rel = self.rel_posix_path
        if not isinstance(rel, str) or not rel:
            raise TypeError("texture rel_posix_path must be a non-empty string")
        if rel.startswith("/") or "\\" in rel or ".." in rel.split("/"):
            raise FaceStagingContractError(
                "texture rel_posix_path must be relative inside the staging dir"
            )
        if not isinstance(self.sha256, str) or not _SHA256.match(self.sha256):
            raise FaceStagingContractError("texture sha256 must be 64 lowercase hex")
        if (
            isinstance(self.byte_size, bool)
            or not isinstance(self.byte_size, int)
            or self.byte_size < 1
        ):
            raise FaceStagingContractError("texture byte_size must be positive")
        if self.color_space != "linear":
            raise FaceStagingContractError("texture color_space must be linear")
        if not isinstance(self.license_spdx, str) or not self.license_spdx:
            raise TypeError("texture license_spdx must be a non-empty string")
        if not isinstance(self.normal_source, str):
            raise TypeError("texture normal_source must be a string")


@dataclass(frozen=True)
class StagedFaceMatchResult:
    """Outcome of one staged orchestration; nothing here is a published asset."""

    golfer_slug: str
    publication_tier: str
    used_fallback: bool
    fallback_reason: str | None
    morph_weights: NDArray[np.float64]
    v_fit_m: NDArray[np.float64]
    manifest_path: Path


def solve_masked_canonical_delta(
    fit_input: CanonicalBasisFitInput, settings: StagingOrchestratorSettings
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Masked ridge fit of the shape basis to the observed vertex targets.

    Precondition: skin weight rows sum to one within ``skin_weight_sum_atol``.
    Postconditions: locked (mask == 0) vertices keep an exactly zero delta,
    ``|beta|_inf <= max_morph_weight`` and every vertex moves at most
    ``max_vertex_delta_m``. ``ridge_lambda`` is relative to the basis' own gain,
    so an informative basis is not shrunk and a rank-deficient one is damped.
    """
    base, mask = fit_input.v_base_m, fit_input.falloff_mask
    count = len(base)
    sums = fit_input.skin_weights.sum(axis=1)
    if (np.abs(sums - 1.0) > settings.skin_weight_sum_atol).any():
        raise FaceStagingContractError("skin_weights rows must sum to 1")
    residuals = (fit_input.observed_vertex_targets_m - base).reshape(3 * count)
    free = np.repeat(mask > 0.0, 3)
    design, target = fit_input.shape_basis_m[free], residuals[free]
    normal = design.T @ design
    gain = float(np.trace(normal)) / normal.shape[0]
    beta = np.zeros(normal.shape[0], dtype=np.float64)
    if gain > 0.0:
        damped = normal + settings.ridge_lambda * gain * np.eye(normal.shape[0])
        beta = np.linalg.solve(damped, design.T @ target)
    beta = np.clip(beta, -settings.max_morph_weight, settings.max_morph_weight)
    delta = (fit_input.shape_basis_m @ beta).reshape(count, 3) * mask[:, None]
    if np.any(delta[mask == 0.0] != 0.0):
        raise FaceStagingContractError("locked boundary vertices moved")
    lengths = np.linalg.norm(delta, axis=1)
    over = lengths > settings.max_vertex_delta_m
    if over.any():
        delta[over] *= (settings.max_vertex_delta_m / lengths[over])[:, None]
    return base + delta, beta


def verify_appearance_only_parity(
    baseline: PhysicsInvarianceSnapshot,
    candidate: PhysicsInvarianceSnapshot,
    settings: StagingOrchestratorSettings,
) -> None:
    """Fail closed unless the candidate is the same appearance-only MuJoCo build.

    Exactly ``expected_nq`` qpos entries, positive mass, positive principal
    inertia meeting the triangle inequality, ``physics_parity_atol`` parity on
    mass/inertia/joint ranges, and zero contact on every visual face/head geom.
    """
    for name, snapshot in (("baseline", baseline), ("candidate", candidate)):
        if snapshot.nq != settings.expected_nq:
            raise FaceStagingContractError(
                f"appearance-only parity needs nq == {settings.expected_nq}, "
                f"got {name} nq {snapshot.nq}"
            )
        mass, inertia = snapshot.body_mass_kg, snapshot.body_inertia_kgm2
        if np.any(mass <= 0.0) or np.any(inertia <= 0.0):
            raise FaceStagingContractError(f"{name} mass and inertia must be positive")
        first, second, third = inertia.T
        if (
            np.any(first + second + _TRIANGLE_SLACK < third)
            or np.any(second + third + _TRIANGLE_SLACK < first)
            or np.any(first + third + _TRIANGLE_SLACK < second)
        ):
            raise FaceStagingContractError(
                f"{name} principal inertia must satisfy the triangle inequality"
            )
        if np.any(snapshot.visual_geom_contype != 0) or np.any(
            snapshot.visual_geom_conaffinity != 0
        ):
            raise FaceStagingContractError(
                f"{name} visual geoms need contype == 0 and conaffinity == 0"
            )
    for name in ("body_mass_kg", "body_inertia_kgm2", "jnt_range_rad"):
        left, right = getattr(baseline, name), getattr(candidate, name)
        if left.shape != right.shape or not np.allclose(
            left, right, rtol=0.0, atol=settings.physics_parity_atol
        ):
            raise FaceStagingContractError(
                f"{name} parity broke beyond {settings.physics_parity_atol}"
            )


def _staging_root(
    staging_dir: Path | str, settings: StagingOrchestratorSettings
) -> Path:
    """The resolved staging directory, refused inside any tracked repo tree."""
    raw = Path(staging_dir)
    if ".." in raw.parts:
        raise FaceStagingContractError("staging_dir must not traverse with '..'")
    resolved = raw.resolve()
    for name in settings.forbidden_repo_subdirs:
        tracked = (REPO_ROOT / name).resolve()
        if resolved == tracked or tracked in resolved.parents:
            raise FaceStagingContractError(
                f"staging_dir must live outside the tracked tree {tracked}"
            )
    return resolved


def _verify_digest(root: Path, rel: object, sha: object, size: object) -> None:
    """Seal one staged file: relative path, 64-hex digest and byte-size parity."""
    if not (
        isinstance(rel, str)
        and rel
        and isinstance(sha, str)
        and _SHA256.match(sha)
        and isinstance(size, int)
        and not isinstance(size, bool)
        and size > 0
    ):
        raise FaceStagingContractError(
            "a staged file record needs a path, a 64-hex sha256 and a byte size"
        )
    if rel.startswith("/") or "\\" in rel or ".." in rel.split("/"):
        raise FaceStagingContractError(
            f"staged file {rel!r} is not a relative posix path"
        )
    path = (root / rel).resolve()
    if root not in path.parents:
        raise FaceStagingContractError(f"staged file {rel!r} escapes the staging dir")
    if not path.is_file():
        raise FaceStagingContractError(f"staged file {rel!r} is missing from staging")
    payload = path.read_bytes()
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != sha:
        raise FaceStagingContractError(f"staged file {rel!r} drifted from its seal")


def _verify_texture(
    root: Path, texture: StagedTextureRef, settings: StagingOrchestratorSettings
) -> None:
    """Permissive licence, non-luminance normal source, and an intact seal."""
    if texture.normal_source not in settings.allowed_normal_sources:
        raise FaceStagingContractError(
            f"normal_source {texture.normal_source!r} is not permitted; "
            "B&W luminance-derived normals stay off MuJoCo assets"
        )
    if texture.license_spdx not in settings.allowed_spdx_licenses:
        raise FaceStagingContractError(
            f"texture license_spdx {texture.license_spdx!r} is not permissive"
        )
    _verify_digest(root, texture.rel_posix_path, texture.sha256, texture.byte_size)


def write_staging_manifest(
    staging_dir: Path | str,
    payload: dict[str, Any],
    settings: StagingOrchestratorSettings,
) -> Path:
    """Write the sealed canonical MANIFEST.json; refuse tracked destinations.

    Preconditions: ``publication_tier`` is ``staging_only``, the schema matches,
    and every ``files`` record still seals a payload in the staging directory.
    """
    root = _staging_root(staging_dir, settings)
    if payload.get("publication_tier") != PUBLICATION_TIER:
        raise FaceStagingContractError(f"publication_tier must be {PUBLICATION_TIER}")
    if payload.get("schema_version") != MANIFEST_SCHEMA:
        raise FaceStagingContractError(f"schema_version must be {MANIFEST_SCHEMA}")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise FaceStagingContractError("a sealed manifest needs staged file records")
    for record in files:
        _verify_digest(
            root, record["rel_posix_path"], record["sha256"], record["byte_size"]
        )
    root.mkdir(parents=True, exist_ok=True)
    path = root / MANIFEST_NAME
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def run_staged_face_match(
    golfer_slug: str,
    staging_dir: Path | str,
    photo_qc: PhotoQcVerdict,
    fit_input: CanonicalBasisFitInput,
    baseline_physics: PhysicsInvarianceSnapshot,
    candidate_physics: PhysicsInvarianceSnapshot,
    texture_ref: StagedTextureRef,
    settings: StagingOrchestratorSettings,
) -> StagedFaceMatchResult:
    """Fit, gate and seal one staged face match; nothing is published to assets.

    Preconditions: ``golfer_slug`` matches ``^[a-z0-9_]+$``, the staging dir is
    untracked, the texture is permissive and sealed, and the candidate physics
    is the same appearance-only build. Postconditions: a passed photo QC gives
    a masked bounded fit, a failed one the exact zero-delta neutral fallback,
    and MANIFEST.json seals the payload at ``publication_tier`` staging_only.
    """
    if not isinstance(golfer_slug, str) or not _SLUG.match(golfer_slug):
        raise FaceStagingContractError(
            f"golfer_slug must match ^[a-z0-9_]+$, got {golfer_slug!r}"
        )
    root = _staging_root(staging_dir, settings)
    _verify_texture(root, texture_ref, settings)
    verify_appearance_only_parity(baseline_physics, candidate_physics, settings)
    if photo_qc.passed:
        v_fit, weights = solve_masked_canonical_delta(fit_input, settings)
        used_fallback, reason = False, None
    else:
        v_fit = fit_input.v_base_m.copy()
        weights = np.zeros(fit_input.shape_basis_m.shape[1], dtype=np.float64)
        used_fallback, reason = True, photo_qc.reason
    payload: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA,
        "publication_tier": PUBLICATION_TIER,
        "appearance_only": True,
        "nq": candidate_physics.nq,
        "golfer_slug": golfer_slug,
        "used_fallback": used_fallback,
        "fallback_reason": reason,
        "morph_weights": [float(value) for value in weights],
        "photo_qc": {
            "passed": photo_qc.passed,
            "sface_cosine": photo_qc.sface_cosine,
            "landmark_rms_norm": photo_qc.landmark_rms_norm,
        },
        "files": [
            {
                "rel_posix_path": texture_ref.rel_posix_path,
                "sha256": texture_ref.sha256,
                "byte_size": texture_ref.byte_size,
                "color_space": texture_ref.color_space,
                "normal_source": texture_ref.normal_source,
                "license_spdx": texture_ref.license_spdx,
            }
        ],
    }
    manifest_path = write_staging_manifest(root, payload, settings)
    return StagedFaceMatchResult(
        golfer_slug,
        PUBLICATION_TIER,
        used_fallback,
        reason,
        weights,
        v_fit,
        manifest_path,
    )
