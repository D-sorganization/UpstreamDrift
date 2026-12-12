"""Fit a ``golfpose_v1`` sequence to a MuJoCo model (PR 2 of #16430).

The bridge is deliberately thin: :func:`adapt_golfpose` owns the native
frame and unit conversion, :func:`retarget_two_stage` owns the IK (ADR-0059
coupled trunk). This module adds the GolfPose-side fail-closed contract:
the caller's ``site_map`` may only name GolfPose keypoints, each model site
at most once, and keypoints whose mean confidence falls below the caller's
threshold are excluded from the fit and reported -- never silently dropped
or silently followed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import mujoco
import numpy as np

from src.shared.python.motion_datasets.golfpose_adapter import adapt_golfpose
from src.shared.python.motion_datasets.golfpose_contract import (
    GOLFPOSE_KEYPOINTS,
    GolfPoseContractError,
    GolfPoseKeypointError,
    GolfPoseSequenceV1,
)
from src.shared.python.motion_datasets.retarget import (
    RetargetOptions,
    RetargetResult,
    retarget_two_stage,
)

_MIN_FIT_KEYPOINTS = 3


@dataclass(frozen=True, eq=False)
class GolfPoseFitResult:
    """A retargeted GolfPose swing plus what the confidence gate excluded."""

    retarget: RetargetResult
    excluded_keypoints: tuple[str, ...]
    dataset_id: str

    @property
    def overall_rmse_m(self) -> float:
        """RMSE in metres over the keypoints that entered the fit."""
        return self.retarget.overall_rmse_m


def _usable_site_map(
    sequence: GolfPoseSequenceV1,
    site_map: Mapping[str, str],
    min_mean_confidence: float,
) -> tuple[dict[str, str], tuple[str, ...]]:
    unknown = sorted(set(site_map) - set(GOLFPOSE_KEYPOINTS))
    if unknown:
        raise GolfPoseKeypointError(
            f"site_map keypoint(s) {unknown} are not GolfPose (17+5) keypoints"
        )
    sites = list(site_map.values())
    duplicated = sorted({site for site in sites if sites.count(site) > 1})
    if duplicated:
        raise GolfPoseKeypointError(
            f"site_map assigns model site(s) {duplicated} to more than one keypoint"
        )
    confidence = sequence.confidence
    if confidence is None or min_mean_confidence <= 0.0:
        return dict(site_map), ()
    excluded = tuple(
        name
        for name in site_map
        if float(np.mean(confidence[:, GOLFPOSE_KEYPOINTS.index(name)]))
        < min_mean_confidence
    )
    usable = {k: v for k, v in site_map.items() if k not in excluded}
    if len(usable) < _MIN_FIT_KEYPOINTS:
        raise GolfPoseContractError(
            f"confidence gate leaves {len(usable)} keypoint(s); at least "
            f"{_MIN_FIT_KEYPOINTS} are required to fit"
        )
    return usable, excluded


def fit_golfpose_sequence(
    model: mujoco.MjModel,
    sequence: GolfPoseSequenceV1,
    site_map: Mapping[str, str],
    *,
    options: RetargetOptions | None = None,
    min_mean_confidence: float = 0.0,
) -> GolfPoseFitResult:
    """Fit ``sequence`` onto ``model`` through ``site_map`` (keypoint -> site).

    Preconditions: ``site_map`` names only GolfPose (17+5) keypoints, each
    model site at most once, and ``0 <= min_mean_confidence <= 1``. Mapped
    keypoints whose mean confidence is below ``min_mean_confidence`` are
    excluded and reported in :attr:`GolfPoseFitResult.excluded_keypoints`;
    excluding below three keypoints fails closed.
    Postconditions: finite ``(T, nq)`` qpos from the two-stage retargeter;
    the result carries the adapted trajectory's provenance ``dataset_id``.
    """
    if not (0.0 <= min_mean_confidence <= 1.0):
        raise GolfPoseContractError(
            f"min_mean_confidence must lie in [0, 1], got {min_mean_confidence!r}"
        )
    usable, excluded = _usable_site_map(sequence, site_map, min_mean_confidence)
    trajectory = adapt_golfpose(sequence)
    result = retarget_two_stage(model, trajectory, usable, options=options)
    if not bool(np.all(np.isfinite(result.qpos))):
        raise GolfPoseContractError("fitted qpos must be finite")
    return GolfPoseFitResult(
        retarget=result,
        excluded_keypoints=excluded,
        dataset_id=trajectory.provenance.dataset_id,
    )
