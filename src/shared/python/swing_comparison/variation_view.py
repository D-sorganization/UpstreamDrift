"""Headless view model for comparing swing variation bundles (#17879).

Turns a SwingVariationSet into the headline ratio table, per-channel overlay
series and validity badges a client draws. It computes no physics and imports
no engine or GUI toolkit. Bundle schema v1 carries joint torques and shaft
coordinates only, so grip wrench and ground reaction rows are not produced.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from src.shared.python.swing_comparison.variation import (
    SwingVariationBundle,
    SwingVariationSet,
    ValidityStatus,
)

Axis = Literal["phase", "time"]

FAILED_PLACEHOLDER = "no data — solver failed"
FIXTURE_WATERMARK = "FIXTURE DATA"
NEAR_ZERO = 1e-9
SPEED_BASIS = "clubhead speed at the detected pre-contact impact"
ARC_BASIS = "requested grip-center backswing arc scale"


@dataclass(frozen=True)
class VariationColumn:
    """One variant: its badge, arc request and failed-solve placeholder."""

    bundle_id: str
    badge: str
    arc_length_scale: float
    placeholder: str | None


@dataclass(frozen=True)
class RatioCell:
    """Measured value and ratio to baseline; None means not available."""

    bundle_id: str
    value: float | None
    ratio: float | None
    predicted_ratio: float | None
    deviation: float | None

    @property
    def ratio_text(self) -> str:
        """Display text for the measured ratio."""
        return "n/a" if self.ratio is None else f"{self.ratio:.3f}"


@dataclass(frozen=True)
class RatioRow:
    """One quantity across every variant, baseline included."""

    quantity: str
    cells: tuple[RatioCell, ...]


@dataclass(frozen=True)
class OverlaySeries:
    """One bundle's channel on one axis, with its top and impact markers."""

    bundle_id: str
    quantity: str
    x: tuple[float, ...]
    y: tuple[float, ...]
    top_x: float
    impact_x: float


@dataclass(frozen=True)
class ComparisonView:
    """Everything a comparison client renders, with no further arithmetic."""

    columns: tuple[VariationColumn, ...]
    ratio_rows: tuple[RatioRow, ...]
    watermark: str | None
    bundles: tuple[SwingVariationBundle, ...]
    speed_basis: str = SPEED_BASIS
    arc_basis: str = ARC_BASIS

    def overlay(self, axis: Axis) -> tuple[OverlaySeries, ...]:
        """Series for every solved channel, against phase or elapsed seconds."""
        if axis not in ("phase", "time"):
            raise ValueError(f"Unknown axis: {axis!r}")
        return tuple(
            series for bundle in self.bundles for series in _series(bundle, axis)
        )

    def y_limits(self, quantity: str) -> tuple[float, float]:
        """Shared (min, max) of one channel over all bundles, for small multiples."""
        values = [
            value
            for series in self.overlay("phase")
            if series.quantity == quantity
            for value in series.y
        ]
        if not values:
            raise ValueError(f"No data for quantity: {quantity!r}")
        return min(values), max(values)


def _channels(bundle: SwingVariationBundle) -> dict[str, tuple[float, ...]]:
    """Time histories of each solved channel; absent channels are omitted."""
    histories: dict[str, list[float]] = {}
    for sample in bundle.samples:
        groups = (
            ("joint_torque_nm", sample.loads and sample.loads.joint_torques_nm),
            ("shaft_q", sample.shaft_q),
        )
        for name, vector in groups:
            for index, value in enumerate(vector or ()):
                histories.setdefault(f"{name}[{index}]", []).append(value)
    return {name: tuple(values) for name, values in histories.items()}


def _series(bundle: SwingVariationBundle, axis: Axis) -> list[OverlaySeries]:
    top, impact = bundle.top_index, bundle.impact_index
    if top is None or impact is None:
        return []
    x = tuple(s.phase if axis == "phase" else s.time_s for s in bundle.samples)
    return [
        OverlaySeries(bundle.bundle_id, name, x, y, x[top], x[impact])
        for name, y in _channels(bundle).items()
    ]


def _scalars(bundle: SwingVariationBundle) -> dict[str, float]:
    """Headline numbers: measured clubhead speed and peak absolute channels."""
    scalars = {
        f"peak_{name}": max(abs(value) for value in values)
        for name, values in _channels(bundle).items()
    }
    if bundle.achieved_chs_mph is not None:
        scalars["clubhead_speed_mph"] = bundle.achieved_chs_mph
    return scalars


def _cell(
    bundle_id: str,
    value: float | None,
    reference: float | None,
    predicted: float | None,
) -> RatioCell:
    ratio = None
    if value is not None and reference is not None and abs(reference) > NEAR_ZERO:
        ratio = value / reference
    deviation = None
    if ratio is not None and predicted is not None:
        deviation = ratio - predicted
    return RatioCell(bundle_id, value, ratio, predicted, deviation)


def _require_comparable(
    baseline: SwingVariationBundle, bundles: tuple[SwingVariationBundle, ...]
) -> None:
    """Require one width per available channel, even if the baseline lacks it."""
    widths: dict[int, int] = {}
    for bundle in bundles:
        if bundle.shaft_model_id != baseline.shaft_model_id:
            raise ValueError(f"Bundle {bundle.bundle_id} uses a different shaft")
        if not bundle.samples:
            continue
        # A bundle has constant dimensions throughout its history. Zero denotes
        # an absent channel, so the first bundle supplying it sets its width.
        for index, width in enumerate(bundle.samples[0].dimensions()):
            if width and widths.setdefault(index, width) != width:
                raise ValueError(f"Bundle {bundle.bundle_id} has other channel sizes")


def _require_prediction(target: tuple[str, str], value: object) -> None:
    """A reference ratio must be a finite positive number; bool is not a number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= sys.float_info.max
    ):
        raise ValueError(
            f"Prediction for {target} must be a finite positive number: {value!r}"
        )


def build_comparison_view(
    group: SwingVariationSet,
    *,
    baseline_bundle_id: str,
    predictions: Mapping[tuple[str, str], float] | None = None,
) -> ComparisonView:
    """Build the comparison view of every bundle against one baseline bundle.

    The baseline must name a member. All members share one shaft model and
    agree on the width of each channel they supply. Missing channels do not
    establish a width. Predictions map (bundle_id, quantity) to
    a finite positive alpha-squared ratio, accepted only for existing cells
    of same-path variants (arc_length_scale equal to the baseline's).
    Postcondition: every row holds one cell per column, in column order.
    Raises ValueError when a precondition is violated.
    """
    bundles = group.bundles
    baseline = next((b for b in bundles if b.bundle_id == baseline_bundle_id), None)
    if baseline is None:
        raise ValueError(f"Unknown baseline_bundle_id: {baseline_bundle_id}")
    _require_comparable(baseline, bundles)

    scalars = {bundle.bundle_id: _scalars(bundle) for bundle in bundles}
    quantities = sorted({name for values in scalars.values() for name in values})
    references = dict(predictions or {})
    arcs = {bundle.bundle_id: bundle.arc_length_scale for bundle in bundles}
    for (bundle_id, quantity), value in references.items():
        if bundle_id not in arcs or quantity not in scalars[bundle_id]:
            raise ValueError(f"Unknown prediction target: {bundle_id} {quantity}")
        if arcs[bundle_id] != baseline.arc_length_scale:
            raise ValueError(f"No alpha-squared reference for arc variant {bundle_id}")
        _require_prediction((bundle_id, quantity), value)

    rows = tuple(
        RatioRow(
            quantity,
            tuple(
                _cell(
                    bundle_id,
                    values.get(quantity),
                    scalars[baseline_bundle_id].get(quantity),
                    references.get((bundle_id, quantity)),
                )
                for bundle_id, values in scalars.items()
            ),
        )
        for quantity in quantities
    )
    columns = tuple(
        VariationColumn(
            bundle.bundle_id,
            bundle.validity.value,
            bundle.arc_length_scale,
            f"{FAILED_PLACEHOLDER}: {bundle.failure_reason}"
            if bundle.validity is ValidityStatus.SOLVER_FAILED
            else None,
        )
        for bundle in bundles
    )
    fixture = any(bundle.source == "fixture" for bundle in bundles)
    return ComparisonView(
        columns, rows, FIXTURE_WATERMARK if fixture else None, bundles
    )
