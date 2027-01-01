"""Frame-alignment parity gate for OpenSim 4.6 (#16346 AC-05).

OpenSim reports positions in its Y-up ground frame (+X anterior, +Y up, +Z to
the subject's right). UpstreamDrift's canonical frame is right-handed Z-up.
This gate rotates named OpenSim points with the shared
:func:`~src.engines.physics_engines.opensim.python.motion_matching.coord_map.frame_y_up_to_z_up`
helper and compares them, by name, with reference points already in Z-up. It
catches a missing or doubled axis swap, which would leave the golfer lying
down.

Tolerances are settings in ``src/config/osim46_frame_parity.json``. They have
no cited source yet and are marked ``provisional``, a status every receipt
carries. The module is pure contract code: it never imports ``opensim``, and
every check raises explicitly, so it also holds under ``python -O``.
"""

from __future__ import annotations

import json
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.engines.physics_engines.opensim.python.motion_matching.coord_map import (
    frame_y_up_to_z_up,
)
from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OpenSim46ContractError,
)
from src.engines.physics_engines.opensim.python.osim46_state_contract import (
    FloatVector,
    frozen_real_array,
)

FRAME_PARITY_CONFIG_PATH = (
    Path(__file__).resolve().parents[4] / "config" / "osim46_frame_parity.json"
)
_SCHEMA = "osim46-frame-parity/1"
BOUNDS_STATUSES = ("provisional",)
_XYZ = 3  # a position has three Cartesian components
_FRAME_RANK = 2  # a rigid frame needs points spanning at least a plane


class OpenSimFrameParityError(OpenSim46ContractError):
    """Raised when frame-parity settings or inputs cannot support a verdict."""


def _is_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _positive_length(name: str, value: object) -> float:
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise OpenSimFrameParityError(f"{name} must be a real length in m", value)
    length = float(value)
    if not math.isfinite(length) or length <= 0.0:
        raise OpenSimFrameParityError(f"{name} must be finite and > 0 m", value)
    return length


@dataclass(frozen=True)
class FrameParitySettings:
    """Tolerances of the frame-parity gate.

    Postconditions: lengths are plain finite floats above zero, the RMS limit
    does not exceed the point limit, ``min_points`` is a plain ``int`` of at
    least 3, and ``bounds_status`` is a known status.
    """

    max_point_error_m: float
    max_rms_error_m: float
    min_points: int
    min_frame_spread_m: float
    bounds_status: str

    def __post_init__(self) -> None:
        for name in ("max_point_error_m", "max_rms_error_m", "min_frame_spread_m"):
            object.__setattr__(self, name, _positive_length(name, getattr(self, name)))
        if self.max_rms_error_m > self.max_point_error_m:
            raise OpenSimFrameParityError(
                "max_rms_error_m must not exceed max_point_error_m: an RMS is "
                "never larger than the largest error it summarises"
            )
        points = self.min_points
        if _is_bool(points) or not isinstance(points, numbers.Integral):
            raise OpenSimFrameParityError("min_points must be an integer", points)
        if int(points) < _XYZ:
            raise OpenSimFrameParityError(
                f"min_points must be >= {_XYZ} to fix a rigid frame", points
            )
        object.__setattr__(self, "min_points", int(points))
        if self.bounds_status not in BOUNDS_STATUSES:
            raise OpenSimFrameParityError(
                f"bounds_status must be one of {BOUNDS_STATUSES}", self.bounds_status
            )


def load_frame_parity_settings(
    path: Path = FRAME_PARITY_CONFIG_PATH,
) -> FrameParitySettings:
    """Load and validate the frame-parity settings file."""
    raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != _SCHEMA:
        raise OpenSimFrameParityError(
            f"schema_version must be {_SCHEMA!r}", raw.get("schema_version")
        )
    return FrameParitySettings(
        max_point_error_m=raw["max_point_error_m"],
        max_rms_error_m=raw["max_rms_error_m"],
        min_points=raw["min_points"],
        min_frame_spread_m=raw["min_frame_spread_m"],
        bounds_status=raw["bounds_status"],
    )


@dataclass(frozen=True)
class FrameParityReceipt:
    """Frame-parity verdict for one set of named points.

    ``point_errors_m`` is a read-only array of per-point Euclidean errors in
    the order of ``point_names``.
    """

    point_names: tuple[str, ...]
    point_errors_m: FloatVector
    max_error_m: float
    rms_error_m: float
    worst_point: str
    passed: bool
    failure_reasons: tuple[str, ...]
    bounds_status: str

    def __post_init__(self) -> None:
        if self.passed != (not self.failure_reasons):
            raise OpenSimFrameParityError("passed must equal (no failure_reasons)")
        if _is_writeable(self.point_errors_m):
            raise OpenSimFrameParityError("point_errors_m must be read-only")
        if self.worst_point not in self.point_names:
            raise OpenSimFrameParityError("worst_point must be one of point_names")


def _is_writeable(array: FloatVector) -> bool:
    """Return True when ``array`` can still be modified in place."""
    return bool(array.flags.writeable)


def _point_names(names: object, n_min: int) -> tuple[str, ...]:
    if not isinstance(names, tuple) or not names:
        raise OpenSimFrameParityError(
            "point_names must be a non-empty tuple of str", type(names).__name__
        )
    for name in names:
        if not isinstance(name, str) or not name or name != name.strip():
            raise OpenSimFrameParityError(
                "point_names entries must be non-empty, unpadded str", name
            )
    if len(set(names)) != len(names):
        raise OpenSimFrameParityError("point_names must be unique", names)
    if len(names) < n_min:
        raise OpenSimFrameParityError(
            f"need at least min_points={n_min} named points", len(names)
        )
    return names


def _points(name: str, values: object, n_points: int) -> FloatVector:
    array = frozen_real_array(name, values, ndim=2)
    if array.shape != (n_points, _XYZ):
        raise OpenSimFrameParityError(
            f"{name} must have shape ({n_points}, {_XYZ}) to match point_names",
            array.shape,
        )
    return array


def _require_frame_spread(reference: FloatVector, min_spread_m: float) -> None:
    """Raise unless the points span a plane wide enough to reveal a rotation."""
    centred = reference - reference.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False)
    spread = float(singular[_FRAME_RANK - 1]) / math.sqrt(len(reference))
    if spread < min_spread_m:
        raise OpenSimFrameParityError(
            f"reference points spread {spread:.6g} m out of line, below "
            f"min_frame_spread_m={min_spread_m}; they cannot reveal a frame rotation"
        )


def verify_opensim_frame_parity(
    point_names: tuple[str, ...],
    opensim_points_y_up: object,
    reference_points_z_up: object,
    *,
    settings: FrameParitySettings | None = None,
) -> FrameParityReceipt:
    """Check that OpenSim Y-up points match Z-up reference points after rotation.

    Preconditions: ``point_names`` is a tuple of unique, unpadded names, at
    least ``settings.min_points`` long; both arrays are finite, real and of
    shape ``(len(point_names), 3)``; the reference points spread at least
    ``settings.min_frame_spread_m`` out of line. Caller arrays are not mutated.

    Returns:
        A :class:`FrameParityReceipt`; it passes when every point error is at
        most ``max_point_error_m`` and their RMS is at most ``max_rms_error_m``.
    """
    cfg = load_frame_parity_settings() if settings is None else settings
    if not isinstance(cfg, FrameParitySettings):
        raise OpenSimFrameParityError(
            "settings must be FrameParitySettings", type(cfg).__name__
        )
    names = _point_names(point_names, cfg.min_points)
    opensim = _points("opensim_points_y_up", opensim_points_y_up, len(names))
    reference = _points("reference_points_z_up", reference_points_z_up, len(names))
    _require_frame_spread(reference, cfg.min_frame_spread_m)

    errors = np.linalg.norm(frame_y_up_to_z_up(opensim) - reference, axis=1)
    errors.flags.writeable = False
    max_error = float(np.max(errors))
    rms_error = float(np.sqrt(np.mean(np.square(errors))))
    reasons = tuple(
        f"{label}: {measured:.12g} > {limit}"
        for label, measured, limit in (
            ("max_point_error_m", max_error, cfg.max_point_error_m),
            ("max_rms_error_m", rms_error, cfg.max_rms_error_m),
        )
        if measured > limit
    )
    return FrameParityReceipt(
        point_names=names,
        point_errors_m=errors,
        max_error_m=max_error,
        rms_error_m=rms_error,
        worst_point=names[int(np.argmax(errors))],
        passed=not reasons,
        failure_reasons=reasons,
        bounds_status=cfg.bounds_status,
    )
