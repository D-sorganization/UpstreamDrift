"""Interface wrench series from a comparison wire payload. No drawing here."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..core import Interface, MomentumVisuals

AXES = ("x", "y", "z", "magnitude")

QUANTITIES = ("force", "moment")
NOT_DETERMINABLE = "Not Determinable"
SPLIT_NOT_DETERMINABLE = "Combined Only, Split Not Determinable"
_FIELDS = (  # noqa: SIM905 - compact field list
    "subject reference subject_normalised reference_normalised "
    "difference_normalised uncertainty_normalised"
).split()


@dataclass(frozen=True)
class Wrench:
    """One quantity; arrays are (x, y, z, magnitude) x phase, NaN when unknown."""

    quantity: str
    unit: str
    normalised_unit: str
    subject: NDArray[np.float64]
    reference: NDArray[np.float64]
    subject_normalised: NDArray[np.float64]
    reference_normalised: NDArray[np.float64]
    difference_normalised: NDArray[np.float64]
    uncertainty_normalised: NDArray[np.float64]
    estimated: bool
    determinable: bool

    @property
    def label(self) -> str:
        """How well this load is known, for plot titles."""
        if self.determinable:
            return "Estimated" if self.estimated else "Determined"
        prefix = "Estimated; " if self.estimated else ""
        return prefix + SPLIT_NOT_DETERMINABLE


def _split_determinable(wire: Mapping[str, Any], interface: str) -> bool:
    """False when either swing reports a present load that cannot be split.

    A frame without the load is a plot gap and does not count here.
    """
    return all(
        frame["interfaces"][interface]["determinable"]
        for side in ("subject", "reference")
        for frame in wire[side]["frames"]
        if interface in frame["interfaces"]
    )


def extract(wire: Mapping[str, Any]) -> dict[str, Wrench]:
    """Force and moment at the upper/lower interface of a comparison payload.

    Raises:
        ValueError: when the payload has no trace for that interface.
    """
    name = wire["upper_lower_interface"]
    traces = {t["key"]: t for t in wire["traces"]}
    determinable = _split_determinable(wire, name)
    result = {}
    for quantity in QUANTITIES:
        keys = [f"{name}.{quantity}.{axis}" for axis in AXES]
        if not set(keys) <= traces.keys():
            raise ValueError(f"payload has no {name} {quantity} traces")
        rows = [traces[key] for key in keys]
        arrays = {
            field: np.array([row[field] for row in rows], dtype=np.float64)
            for field in _FIELDS
        }
        result[quantity] = Wrench(
            quantity,
            rows[0]["unit"],
            rows[0]["normalised_unit"],
            estimated=any(row["estimated"] for row in rows),
            determinable=determinable,
            **arrays,
        )
    return result


def load_status(frame: Mapping[str, Any], interface: str) -> str:
    """Label how well ``interface`` is known in one wire frame."""
    load = frame["interfaces"].get(interface)
    if load is None:
        return NOT_DETERMINABLE
    if not load["determinable"]:
        return SPLIT_NOT_DETERMINABLE
    return "Estimated" if load["estimated"] else "Determined"


def shared_references(loads: Mapping[str, Wrench]) -> tuple[float, float]:
    """Largest force and moment over both swings, so arrows share one scale."""
    force, moment = (
        float(np.nanmax(np.concatenate([loads[q].subject[3], loads[q].reference[3]])))
        for q in QUANTITIES
    )
    return force, moment


def synthetic_comparison() -> dict:
    """Analytic two-swing payload with a thoracic load and an unknown start."""

    from ..core.compare import Swing, compare, synthetic_pair, to_wire

    def loaded(swing: Swing, gain: float) -> Swing:
        frames = []
        for index, frame in enumerate(swing.visuals.frames):
            phase = 6.0 * index / (len(swing.visuals.frames) - 1)
            load = Interface(
                (0.0, 0.0, 1.2),
                (gain * 120 * np.sin(phase), gain * 60 * np.cos(phase), 300.0),
                (gain * 20.0, gain * 70 * np.cos(phase), gain * 15.0),
                True,
                True,
            )
            known = index >= 10
            frames.append(
                replace(frame, interfaces={"thoracic": load} if known else {})
            )
        visuals: MomentumVisuals = replace(swing.visuals, frames=tuple(frames))
        return replace(swing, visuals=visuals)

    subject, reference = synthetic_pair()
    comparison = compare(
        loaded(subject, 1.3), loaded(reference, 1.0), limits=("Synthetic data",)
    )
    return to_wire(comparison)
