"""Clean one view's 2-D observations with the dynamics prior (C5 + C6).

Applies :func:`.temporal.smooth` joint by joint to a ``view-observations``
payload (the file ``rig ingest`` writes or the synthetic renderer produces):
each joint's pixel track is fitted with the acceleration prior, gross
detections are rejected and *listed*, and the cleaned payload adds a versioned
fit mask and a conservative per-joint pixel standard deviation.

Honesty rules: a rejected observation gets confidence 0 in the output (and
its original coordinates are left in place, not replaced by the fit); the
fitted track is written to a separate ``fit_px`` field with its uncertainty;
and every rejection carries the residual that condemned it. Nothing is
interpolated into ``keypoints_px``.

Output schema ``clean_view_v2`` (:data:`CLEAN_SCHEMA_VERSION`): every frame
also carries ``fit_observed_mask``, and a missing fit is a null coordinate
pair with a null uncertainty. The bundle adjustment re-reads
``keypoints_px`` weighted by detector confidence, so ``fit_px`` and
``fit_uncertainty_px`` are diagnostics for reports and the dynamics prior,
never pseudo-observations; ``fit_observed_mask`` alone decides which slots
count as observed. A file written under the legacy
:data:`LEGACY_CLEAN_SCHEMA_VERSION` has no mask and zeroes its missing fits,
so :func:`require_clean_view_schema` rejects it rather than inventing
detections.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.shared.python.core.contracts import require

from .bundle import frame_index
from .temporal import SmootherOptions, smooth

CLEAN_SCHEMA_VERSION = "clean_view_v2"
LEGACY_CLEAN_SCHEMA_VERSION = "view-observations-clean/1.0.0"
_REGENERATE_HINT = (
    f"regenerate the cleaned views (`python3 -m motion_capture.rig reconstruct "
    f"--session <take>`) so they are written as {CLEAN_SCHEMA_VERSION}"
)


def require_clean_view_schema(payload: Mapping[str, Any], view: str) -> None:
    """Refuse a cleaned view written before the fit-mask schema existed.

    The legacy payload stores a fitted track with zeroed placeholders for
    missing fits and no observation mask, so a missing fit cannot be told
    apart from a real detection downstream; the file is rejected instead of
    silently re-read.
    """
    declared = payload.get("clean_schema_version") or payload.get("schema_version")
    if declared == LEGACY_CLEAN_SCHEMA_VERSION:
        raise ValueError(
            f"view {view}: cleaned schema {LEGACY_CLEAN_SCHEMA_VERSION} is not "
            f"readable by the bundle; {_REGENERATE_HINT}"
        )


def validate_clean_frame(row: Mapping[str, Any]) -> None:
    """Require exact null pairs for missing fits and positive scalar pixel sigma."""
    px = row.get("fit_px")
    unc = row.get("fit_uncertainty_px")
    mask = row.get("fit_observed_mask")
    if (
        row.get("clean_schema_version") != CLEAN_SCHEMA_VERSION
        or not isinstance(mask, list)
        or not isinstance(px, list)
        or not isinstance(unc, list)
        or not len(px) == len(mask) == len(unc)
    ):
        raise ValueError(
            f"invalid clean schema or uncertainty mask; {_REGENERATE_HINT}"
        )
    for valid, xy, sigma in zip(mask, px, unc, strict=True):
        if type(valid) is not bool or not isinstance(xy, list) or len(xy) != 2:
            raise ValueError("invalid fit mask or coordinate pair")
        if not valid:
            if xy != [None, None] or sigma is not None:
                raise ValueError(
                    "unobserved fit requires null coordinates and uncertainty"
                )
        elif (
            not all(type(v) is float and np.isfinite(v) for v in (*xy, sigma))
            or sigma <= 0
        ):
            raise ValueError("expected finite fit and positive uncertainty")


def _fit_mask(fit: np.ndarray, unc: np.ndarray) -> np.ndarray:
    if (
        fit.ndim != 3
        or fit.shape[-1] != 2
        or fit.shape[:2] != unc.shape
        or fit.dtype.kind != "f"
        or unc.dtype.kind != "f"
    ):
        raise ValueError("expected floating fits (T,J,2) and uncertainty (T,J)")
    if np.any(np.isfinite(unc) & (unc <= 0)):
        raise ValueError("fit uncertainty must be positive")
    return np.isfinite(fit).all(axis=2) & np.isfinite(unc)


class JointRejection(BaseModel):
    model_config = ConfigDict(frozen=True)

    frame: int
    joint: str
    residual_px: float
    threshold_px: float


class CleanReport(BaseModel):
    """What cleaning did to one view."""

    model_config = ConfigDict(frozen=True)

    view: str
    frames: int
    joint_names: tuple[str, ...]
    rejected: tuple[JointRejection, ...]
    bound_violations: int
    measurement_sigma_px: dict[str, float]

    @property
    def flagged(self) -> set[tuple[int, int]]:
        """``(frame, joint index)`` pairs for :func:`.metrics.outlier_flag_scores`."""
        index = {n: i for i, n in enumerate(self.joint_names)}
        return {(r.frame, index[r.joint]) for r in self.rejected}


def _tracks(
    payload: Mapping[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray, float]:
    names = list(payload["detector_layout"]["keypoint_names"])
    fps = float(payload["fps"])
    total = int(payload["frames_total"])
    k = len(names)
    px = np.full((total, k, 2), np.nan)
    conf = np.zeros((total, k))
    for row in payload["frames"]:
        t = frame_index(row["time_s"], fps)
        if 0 <= t < total:
            px[t] = np.asarray(row["keypoints_px"], dtype=float)
            conf[t] = np.asarray(row["confidence"], dtype=float)
    return names, px, conf, fps


def clean_view(
    payload: Mapping[str, Any],
    options: SmootherOptions,
    *,
    min_confidence: float = 0.05,
) -> tuple[dict[str, Any], CleanReport]:
    """Return a cleaned copy of ``payload`` and the report of what was rejected.

    ``options.acceleration_sigma`` is in pixels per second squared. Detections
    with confidence below ``min_confidence`` are treated as unobserved.
    Postcondition: the cleaned payload has the same frames and keypoint order;
    rejected observations have confidence 0 and untouched coordinates.
    """
    require(0.0 <= min_confidence <= 1.0, "min_confidence in [0, 1]", min_confidence)
    names, px, conf, fps = _tracks(payload)
    total, k, _ = px.shape
    require(total >= 3, "need at least 3 frames to clean", total)
    fit = np.full_like(px, np.nan)
    unc = np.full_like(conf, np.nan)
    clean_conf = conf.copy()
    rejected: list[JointRejection] = []
    sigmas: dict[str, float] = {}
    violations = 0
    for j, name in enumerate(names):
        observed = (
            (conf[:, j] >= min_confidence)
            & (conf[:, j] > 0)
            & np.isfinite(px[:, j]).all(axis=1)
        )
        clean_conf[~observed, j] = 0.0
        z = np.where(observed[:, None], px[:, j, :], np.nan)
        if observed.sum() < 3:
            continue
        result = smooth(z, np.clip(conf[:, j], 0.0, 1.0), fps, options)
        fit[:, j, :] = result.values
        # Conservative isotropic sigma bounds both posterior axis deviations.
        unc[:, j] = np.max(result.uncertainty, axis=1)
        sigmas[name] = float(np.mean(result.measurement_sigma))
        violations += len(result.violations)
        bad = sorted({r.frame for r in result.rejected})
        for t in bad:
            residual = float(np.linalg.norm(px[t, j] - result.values[t]))
            gate = float(max(r.threshold for r in result.rejected if r.frame == t))
            rejected.append(
                JointRejection(
                    frame=t, joint=name, residual_px=residual, threshold_px=gate
                )
            )
            clean_conf[t, j] = 0.0
    mask = _fit_mask(fit, unc)
    out = dict(payload)
    out["clean_schema_version"] = CLEAN_SCHEMA_VERSION
    out["schema_version"] = CLEAN_SCHEMA_VERSION
    frames: list[dict[str, Any]] = []
    null = np.array(None, dtype=object)
    for row in payload["frames"]:
        t = frame_index(row["time_s"], fps)
        new = dict(row)
        new["confidence"] = clean_conf[t].tolist()
        raw = np.asarray(row["keypoints_px"], dtype=float)
        new["keypoints_px"] = np.where(np.isfinite(raw), raw, null).tolist()
        new["clean_schema_version"] = CLEAN_SCHEMA_VERSION
        new["fit_observed_mask"] = mask[t].tolist()
        new["fit_px"] = np.where(mask[t, :, None], fit[t], null).tolist()
        new["fit_uncertainty_px"] = np.where(mask[t], unc[t], null).tolist()
        validate_clean_frame(new)
        frames.append(new)
    out["frames"] = frames
    out["provenance"] = {
        **dict(payload.get("provenance", {})),
        "cleaned_with": "reconstruct.clean",
        "acceleration_sigma_px_s2": options.acceleration_sigma,
        "rejections": len(rejected),
    }
    report = CleanReport(
        view=str(payload["view"]),
        frames=total,
        joint_names=tuple(names),
        rejected=tuple(rejected),
        bound_violations=violations,
        measurement_sigma_px=sigmas,
    )
    return out, report
