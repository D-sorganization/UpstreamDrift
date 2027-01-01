"""Address posture targets, bands and read-out as settings (#15277).

The owner asked for a neutral lower back and a slight forward bend in the
thoracic region at address, with every number a setting. The values live in
``src/config/golf_address_posture.json``; this module loads and validates them
and reports where a pose sits against its bands. It imports no engine code.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SETTINGS_PATH = (
    Path(__file__).resolve().parents[4] / "config" / "golf_address_posture.json"
)


def _finite(value: Any, label: str) -> float:
    out = float(value) if not isinstance(value, (str, bool)) else math.nan
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def load_address_posture_settings(path: Path | None = None) -> dict[str, Any]:
    """Load and check the posture settings.

    Preconditions: the file holds ``targets_deg`` with finite targets,
    ``bands_deg`` with a non-negative half-width for each target, and
    non-negative ``posture_weight`` and ``max_foot_shift_m``. Raises ``ValueError`` otherwise.
    """
    data = json.loads((path or DEFAULT_SETTINGS_PATH).read_text(encoding="utf-8"))
    targets = {k: _finite(v, f"target {k}") for k, v in data["targets_deg"].items()}
    bands = {k: _finite(v, f"band {k}") for k, v in data["bands_deg"].items()}
    if set(bands) != set(targets) or any(b < 0.0 for b in bands.values()):
        raise ValueError("band half-widths must be non-negative, one per target")
    weight = _finite(data["posture_weight"], "posture_weight")
    if weight < 0.0:
        raise ValueError("posture_weight must be non-negative")
    foot_shift = _finite(data["max_foot_shift_m"], "max_foot_shift_m")
    if foot_shift < 0.0:
        raise ValueError("max_foot_shift_m must be non-negative")
    return {
        "provenance": dict(data["provenance"]),
        "targets_deg": targets,
        "bands_deg": bands,
        "posture_weight": weight,
        "max_foot_shift_m": foot_shift,
    }


def address_posture_readout(
    q: Any, coordinate_order: Sequence[str], path: Path | None = None
) -> dict[str, dict[str, float | bool]]:
    """Per posture joint: angle (deg), target, band, and whether it is inside.

    ``q`` is in ``coordinate_order`` (radians). Raises ``ValueError`` when its
    length does not match the order or a posture joint is not in it.
    """
    settings = load_address_posture_settings(path)
    values = np.asarray(q, dtype=float)
    if values.shape != (len(coordinate_order),):
        raise ValueError("q needs one value per coordinate")
    out: dict[str, dict[str, float | bool]] = {}
    for name, target in settings["targets_deg"].items():
        if name not in coordinate_order:
            raise ValueError(f"posture joint {name} is not a coordinate")
        angle = float(np.degrees(values[list(coordinate_order).index(name)]))
        band = settings["bands_deg"][name]
        out[name] = {
            "angle_deg": angle,
            "target_deg": target,
            "band_deg": band,
            "in_band": abs(angle - target) <= band,
        }
    return out


def posture_targets_rad(path: Path | None = None) -> Mapping[str, float]:
    """The target angles in radians, as ``refit_arms_to_club`` takes them."""
    targets = load_address_posture_settings(path)["targets_deg"]
    return {name: math.radians(deg) for name, deg in targets.items()}
