"""Fit a ``golfpose_v1`` sequence to a MuJoCo model (PR 2 of #16430).

The bridge is deliberately thin: :func:`adapt_golfpose` owns the native
frame and unit conversion, :func:`retarget_two_stage` owns the IK (ADR-0059
coupled trunk). This module adds the GolfPose-side fail-closed contract:
the caller's ``site_map`` may only name GolfPose keypoints, each model site
at most once, and per-frame confidence weights down-weight locally
occluded samples instead of discarding whole keypoints or swings (#17849).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import mujoco
import numpy as np

from src.shared.python.motion_datasets.canonical import has_bool_or_string_element
from src.shared.python.motion_datasets.golfpose_adapter import adapt_golfpose
from src.shared.python.motion_datasets.golfpose_contract import (
    CLUB_KEYPOINTS_5,
    GOLFPOSE_KEYPOINTS,
    GolfPoseContractError,
    GolfPoseFrameError,
    GolfPoseKeypointError,
    GolfPoseSequenceV1,
)
from src.shared.python.motion_datasets.retarget import (
    RetargetOptions,
    RetargetResult,
    retarget_two_stage,
)

_MIN_FIT_KEYPOINTS = 3
_MAX_SITE_MAP_DEPTH = 16

DEFAULT_GOLFPOSE_CLUB_HAND_SITE_MAP: Final[dict[str, str]] = {
    name: name for name in CLUB_KEYPOINTS_5
}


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


def _validated_float(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise GolfPoseContractError(f"{name}: expected a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise GolfPoseContractError(
            f"{name}: expected a number, got {value!r}"
        ) from exc
    ok = math.isfinite(number) and (number > 0.0 if positive else 0.0 <= number <= 1.0)
    if not ok:
        bound = "> 0" if positive else "[0, 1]"
        raise GolfPoseContractError(f"{name} must be finite in {bound}, got {value!r}")
    return number


def _validated_threshold(name: str, value: Any) -> float:
    return _validated_float(name, value)


def _validated_power(value: Any) -> float:
    return _validated_float("confidence_power", value, positive=True)


def _validated_bool(name: str, value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise GolfPoseContractError(f"{name}: expected a bool, got {value!r}")
    return bool(value)


def compute_frame_confidence_weights(
    confidence: Any,
    *,
    min_frame_confidence: Any = 0.0,
    confidence_power: Any = 1.0,
    expected_frames: Any = None,
    fail_on_empty_frame: Any = True,
    strict_frame_floor: Any = False,
    positions: Any = None,
) -> np.ndarray:
    """Per-frame weight matrix ``W[t, k]`` from ``(T, K)`` confidence.

    ``W = confidence ** confidence_power`` where
    ``confidence >= min_frame_confidence``, else ``0.0``. All validation
    runs before coercion. Raises :class:`GolfPoseContractError` for
    bool/NaN/inf/out-of-range values and :class:`GolfPoseFrameError`
    for shape mismatches or empty frames.
    """
    threshold = _validated_threshold("min_frame_confidence", min_frame_confidence)
    power = _validated_power(confidence_power)
    fail_empty = _validated_bool("fail_on_empty_frame", fail_on_empty_frame)
    strict = _validated_bool("strict_frame_floor", strict_frame_floor)
    if expected_frames is not None:
        if isinstance(expected_frames, (bool, np.bool_)) or not isinstance(
            expected_frames, (int, np.integer)
        ):
            raise GolfPoseContractError(
                f"expected_frames: expected an int, got {expected_frames!r}"
            )
        if int(expected_frames) < 0:
            raise GolfPoseContractError("expected_frames must be >= 0")
    if isinstance(confidence, (bool, str, bytes)):
        raise GolfPoseContractError(
            f"confidence: expected a numeric array, got {confidence!r}"
        )
    if has_bool_or_string_element(confidence):
        raise GolfPoseContractError(
            "confidence: expected a numeric array, got bool/string element"
        )
    try:
        raw = np.asarray(confidence)
    except (TypeError, ValueError) as exc:
        raise GolfPoseContractError(f"confidence: not a numeric array: {exc}") from exc
    if raw.dtype == bool or raw.dtype.kind in "USO":
        raise GolfPoseContractError(
            f"confidence: expected a numeric array, got dtype {raw.dtype}"
        )
    if raw.ndim != 2:
        raise GolfPoseFrameError(
            f"confidence: expected 2-D (T, K), got shape {raw.shape}"
        )
    if expected_frames is not None and raw.shape[0] != int(expected_frames):
        raise GolfPoseFrameError(
            f"confidence: {raw.shape[0]} frame(s) != expected_frames {int(expected_frames)}"
        )
    if positions is not None:
        pos_raw = np.asarray(positions)
        if pos_raw.ndim < 1 or pos_raw.shape[0] != raw.shape[0]:
            raise GolfPoseFrameError(
                f"confidence: {raw.shape[0]} frame(s) != positions {pos_raw.shape[:1]}"
            )
    try:
        values = np.asarray(confidence, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise GolfPoseContractError(f"confidence: not a numeric array: {exc}") from exc
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise GolfPoseFrameError(f"confidence: empty shape {values.shape}")
    if not np.all(np.isfinite(values)):
        raise GolfPoseContractError("confidence: contains NaN or infinite values")
    if np.any((values < 0.0) | (values > 1.0)):
        raise GolfPoseContractError("confidence: values must lie in [0, 1]")
    active = (values >= threshold) & np.isfinite(values)
    weights = np.where(active, np.power(values, power), 0.0)
    weights = np.array(weights, dtype=np.float64, copy=True)
    counts = np.sum(weights > 0.0, axis=1)
    if fail_empty and bool(np.any(counts == 0)):
        raise GolfPoseFrameError(
            "confidence: frame(s) with zero active keypoints: "
            f"{np.flatnonzero(counts == 0).tolist()}"
        )
    if strict and fail_empty and bool(np.any(counts < _MIN_FIT_KEYPOINTS)):
        raise GolfPoseFrameError(
            f"confidence: frame(s) below {_MIN_FIT_KEYPOINTS} active keypoints: "
            f"{np.flatnonzero(counts < _MIN_FIT_KEYPOINTS).tolist()}"
        )
    if bool(np.all(weights == 0.0)):
        raise GolfPoseFrameError("confidence: all-zero across the entire sequence")
    return weights


def _check_depth_and_cycles(value: Any, name: str) -> None:
    # Iterative DFS; `path` holds ids on the current branch only.
    stack: list[tuple[Any, int, frozenset[int]]] = [(value, 0, frozenset())]
    while stack:
        node, depth, path = stack.pop()
        if depth > _MAX_SITE_MAP_DEPTH:
            raise GolfPoseContractError(
                f"{name}: nesting exceeds depth {_MAX_SITE_MAP_DEPTH}"
            )
        if isinstance(node, Mapping):
            node_id = id(node)
            if node_id in path:
                raise GolfPoseContractError(f"{name}: cyclic mapping detected")
            child_path = path | {node_id}
            for child in list(node.values()):
                stack.append((child, depth + 1, child_path))
        elif isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
            node_id = id(node)
            if node_id in path:
                raise GolfPoseContractError(f"{name}: cyclic sequence detected")
            child_path = path | {node_id}
            for child in list(node):
                stack.append((child, depth + 1, child_path))


def validate_golfpose_site_map(
    model: Any,
    site_map: Any,
    *,
    required_keypoints: Any = CLUB_KEYPOINTS_5,
) -> dict[str, str]:
    """Validate a keypoint -> MuJoCo-site map fail-closed; return a ``dict``.

    Raises :class:`GolfPoseContractError` for a non-mapping or a cyclic or
    over-deep one, and :class:`GolfPoseKeypointError` for unmapped
    ``required_keypoints``, keys that are not GolfPose keypoints, a site
    assigned to more than one keypoint, and sites absent from ``model``.

    :func:`fit_golfpose_sequence` applies these checks with no required
    keypoints, so body-only maps still fit. Call this first with the default
    ``required_keypoints`` when the club and hands must be bound.
    """
    if not isinstance(site_map, Mapping):
        raise GolfPoseContractError(
            f"site_map: expected a mapping, got {type(site_map).__name__}"
        )
    _check_depth_and_cycles(site_map, "site_map")
    if isinstance(required_keypoints, (str, bytes)) or not isinstance(
        required_keypoints, Sequence
    ):
        raise GolfPoseContractError("required_keypoints: expected a sequence of names")
    required = tuple(required_keypoints)
    if any(not isinstance(name, str) for name in required):
        raise GolfPoseContractError("required_keypoints: every entry must be a string")
    missing = [name for name in required if name not in site_map]
    if missing:
        raise GolfPoseKeypointError(
            f"site_map: required keypoint(s) {missing} are not mapped"
        )
    resolved: dict[str, str] = {}
    for key, site_name in site_map.items():
        if not isinstance(key, str) or not isinstance(site_name, str):
            raise GolfPoseKeypointError(
                f"site_map: keys and site names must be strings, got {key!r}: {site_name!r}"
            )
        resolved[key] = site_name
    unknown = sorted(set(resolved) - set(GOLFPOSE_KEYPOINTS))
    if unknown:
        raise GolfPoseKeypointError(
            f"site_map keypoint(s) {unknown} are not GolfPose (17+5) keypoints"
        )
    sites = list(resolved.values())
    duplicated = sorted({site for site in sites if sites.count(site) > 1})
    if duplicated:
        raise GolfPoseKeypointError(
            f"site_map assigns model site(s) {duplicated} to more than one keypoint"
        )
    site_obj = mujoco.mjtObj.mjOBJ_SITE
    for key, site_name in resolved.items():
        try:
            site_id = mujoco.mj_name2id(model, site_obj, site_name)
        except Exception as exc:
            raise GolfPoseKeypointError(
                f"site_map: cannot verify site {site_name!r} for keypoint {key!r}: {exc}"
            ) from exc
        if site_id < 0:
            raise GolfPoseKeypointError(
                f"site_map: site {site_name!r} for keypoint {key!r} is not in the model"
            )
    return resolved


def _usable_site_map(
    sequence: GolfPoseSequenceV1,
    site_map: Mapping[str, str],
    min_mean_confidence: float,
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Drop keypoints below the mean gate from an already validated map."""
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


@dataclass(frozen=True)
class FrameWeightOptions:
    """Per-frame confidence weighting settings for :func:`fit_golfpose_sequence`."""

    min_frame_confidence: float = 0.0
    confidence_power: float = 1.0
    fail_on_empty_frame: bool = True
    strict_frame_floor: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "min_frame_confidence",
            _validated_threshold("min_frame_confidence", self.min_frame_confidence),
        )
        object.__setattr__(
            self,
            "confidence_power",
            _validated_power(self.confidence_power),
        )
        object.__setattr__(
            self,
            "fail_on_empty_frame",
            _validated_bool("fail_on_empty_frame", self.fail_on_empty_frame),
        )
        object.__setattr__(
            self,
            "strict_frame_floor",
            _validated_bool("strict_frame_floor", self.strict_frame_floor),
        )


def _resolve_weight_options(
    min_frame_confidence: Any,
    weight_options: FrameWeightOptions | None,
) -> FrameWeightOptions:
    if weight_options is not None:
        if not isinstance(weight_options, FrameWeightOptions):
            raise GolfPoseContractError(
                "weight_options: expected FrameWeightOptions, "
                f"got {type(weight_options).__name__}"
            )
        if min_frame_confidence is not None:
            raise GolfPoseContractError(
                "Specify either weight_options or min_frame_confidence, not both"
            )
        return weight_options
    threshold = 0.0 if min_frame_confidence is None else min_frame_confidence
    return FrameWeightOptions(min_frame_confidence=threshold)


def fit_golfpose_sequence(
    model: mujoco.MjModel,
    sequence: GolfPoseSequenceV1,
    site_map: Mapping[str, str],
    *,
    options: RetargetOptions | None = None,
    min_mean_confidence: Any = 0.0,
    min_frame_confidence: Any = None,
    weight_options: FrameWeightOptions | None = None,
) -> GolfPoseFitResult:
    """Fit ``sequence`` onto ``model`` through ``site_map`` (keypoint -> site).

    Per-frame confidence weights (see
    :func:`compute_frame_confidence_weights`) are passed to the
    retargeter, so a locally occluded keypoint is down-weighted in that
    frame only. Configure weighting via ``weight_options`` (a
    :class:`FrameWeightOptions` instance) or the shorthand
    ``min_frame_confidence`` threshold. Legacy compat: a non-zero
    ``min_mean_confidence`` excludes whole keypoints and reports them in
    ``excluded_keypoints``; otherwise it stays empty. Excluding below
    three keypoints fails closed. ``site_map`` must pass
    :func:`validate_golfpose_site_map`; club and hand keypoints are optional.
    """
    mean_threshold = _validated_threshold("min_mean_confidence", min_mean_confidence)
    resolved_weights = _resolve_weight_options(min_frame_confidence, weight_options)
    valid_map = validate_golfpose_site_map(model, site_map, required_keypoints=())
    usable, excluded = _usable_site_map(sequence, valid_map, mean_threshold)
    keypoint_weights: np.ndarray | None = None
    if sequence.confidence is not None:
        cols = [GOLFPOSE_KEYPOINTS.index(name) for name in usable]
        keypoint_weights = compute_frame_confidence_weights(
            sequence.confidence[:, cols],
            min_frame_confidence=resolved_weights.min_frame_confidence,
            confidence_power=resolved_weights.confidence_power,
            expected_frames=len(sequence.frames),
            fail_on_empty_frame=resolved_weights.fail_on_empty_frame,
            strict_frame_floor=resolved_weights.strict_frame_floor,
        )
    trajectory = adapt_golfpose(sequence)
    result = retarget_two_stage(
        model, trajectory, usable, options=options, keypoint_weights=keypoint_weights
    )
    if not bool(np.all(np.isfinite(result.qpos))):
        raise GolfPoseContractError("fitted qpos must be finite")
    return GolfPoseFitResult(
        retarget=result,
        excluded_keypoints=excluded,
        dataset_id=trajectory.provenance.dataset_id,
    )
