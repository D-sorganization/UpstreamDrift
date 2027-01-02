"""Request/response models for the swing report web routes (issue #12330).

The web dialog mirrors the PyQt ``SwingReportDialog`` (#12329): it receives the
Python ``ReportViewModel`` rows, which are text only, so no numeric value of a
withheld quantity can reach the browser (fail-closed policy of #10382).

The capture models (#17825) mirror ``capture_report`` and ``capture_comparison``,
which also serve the ``swing-report`` command.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.shared.python.reporting.curve_limits import (
    MAX_CURVE_CHANNELS as MAX_CURVE_CHANNELS,
)
from src.shared.python.reporting.curve_limits import (
    MAX_CURVE_FRAMES as MAX_CURVE_FRAMES,
)
from src.shared.python.reporting.curve_limits import (
    MAX_JSON_DEPTH as MAX_JSON_DEPTH,
)

SwingReportMode = Literal["full", "custom"]

#: Hardening caps (#17870): fail closed with 422 before large allocations.
MAX_HTTP_BODY_BYTES = 10 * 1024 * 1024


class SwingReportViewRequest(BaseModel):
    """A ``swing-report-v1`` document to show; validated by the route."""

    report: dict[str, Any] = Field(..., description="swing-report-v1 document")


class SwingReportExportRequest(BaseModel):
    """Export a Full or Custom selection of a report as the S4 package."""

    report: dict[str, Any] = Field(..., description="swing-report-v1 document")
    mode: SwingReportMode = Field("full", description="Full report or Custom")
    plot_ids: list[str] = Field(
        default_factory=list, description="Custom selection (ignored for Full)"
    )

    @model_validator(mode="after")
    def _custom_needs_plots(self) -> SwingReportExportRequest:
        if self.mode == "custom" and not self.plot_ids:
            raise ValueError("custom mode needs at least one plot id")
        return self


class SwingReportPlotRow(BaseModel):
    """One plot as the dialog shows it (text only, never data)."""

    plot_id: str
    title: str
    kind: str
    enabled: bool = Field(..., description="False for a withheld plot")
    status_label: str = Field(..., description="'Not Validated' or advertised")
    detail: str = Field(..., description="Uncertainty text or withheld reason")
    unavailable_reason: str | None = None


class SwingReportViewResponse(BaseModel):
    """Rows of a validated report plus the default Custom selection."""

    report_id: str
    package_filename: str = Field(..., description="Download name of the export")
    rows: list[SwingReportPlotRow]
    default_custom_ids: list[str] = Field(
        ..., description="Enabled plots selected by default in Custom mode"
    )
    plot_choice_keys: dict[str, str] = Field(
        default_factory=dict, description="Eligible local plot ID to portable choice ID"
    )


class SwingCaptureReportRequest(BaseModel):
    """One swing to validate and complete (#17825)."""

    input: dict[str, Any] = Field(
        ..., description="Swing report or swing-report-manifest-v1 document"
    )


class SwingCurve(BaseModel):
    """One quantity on the capture clock; a missing frame is null."""

    units: str
    values: list[float | None] = Field(..., max_length=MAX_CURVE_FRAMES)
    limits: list[float | None] = Field(
        ...,
        max_length=MAX_CURVE_FRAMES,
        description="Largest error of each value, in the same units",
    )


class SwingCurves(BaseModel):
    """Every curve of one swing on its elapsed capture clock."""

    elapsed_ms: list[float] = Field(..., max_length=MAX_CURVE_FRAMES)
    series: dict[str, SwingCurve] = Field(..., max_length=MAX_CURVE_CHANNELS)


class SwingSequenceOrder(BaseModel):
    """Peak order in each sequence convention, and whether they agree."""

    check: Literal["consistent", "differs", "unresolved"]
    order: dict[str, list[str]]


class SwingPlayback(BaseModel):
    """Lines to draw, in world metres with Z up; a missing point is null."""

    elapsed_ms: list[float]
    lines: dict[str, list[list[list[float] | None]]] = Field(
        ..., description="Name to frames to points; ``club`` ends at the clubhead"
    )


class SwingCaptureReport(BaseModel):
    """One swing: the capture manifest, its peak order and its curves."""

    kind: Literal["swing"]
    schema_version: str
    label: str
    manifest: dict[str, Any] = Field(
        ..., description="swing-report-manifest-v1 document"
    )
    sequence_order: SwingSequenceOrder | None
    curves: SwingCurves | None
    playback: SwingPlayback | None


class SwingComparisonRequest(BaseModel):
    """Two reports to compare; differences are comparison minus baseline."""

    baseline: dict[str, Any] = Field(
        ..., description="Swing report, capture manifest or averaged reference"
    )
    comparison: dict[str, Any] = Field(
        ..., description="Swing report, capture manifest or averaged reference"
    )
    pairing: Literal["swing_change", "shot_type", "averaged_reference"] | None = Field(
        None, description="Defaults to swing_change, or to averaged_reference"
    )


class SwingComparisonSide(BaseModel):
    """Which report stands on one side of a comparison."""

    kind: Literal["swing", "averaged"]
    label: str


class SwingComparisonEvent(BaseModel):
    """One event in both swings, in milliseconds from Impact."""

    name: str
    baseline_ms: float
    comparison_ms: float
    delta_ms: float
    bounds_ms: list[float] = Field(..., description="Limits of the difference")
    status: Literal["aligned", "exceeds_uncertainty", "within_uncertainty"]


class SwingComparisonMetric(BaseModel):
    """One metric in both swings, or the reason there is no difference."""

    name: str
    units: str
    event: str | None
    baseline: float | None
    comparison: float | None
    baseline_provenance: str | None
    comparison_provenance: str | None
    delta: float | None
    bounds: list[float] | None = Field(..., description="Limits of the difference")
    percent: float | None = Field(..., description="Peak speeds and gains only")
    status: Literal["exceeds_uncertainty", "within_uncertainty", "unavailable"]
    reason: str | None


class SwingComparisonOrder(BaseModel):
    """Peak order of each swing; never given for an averaged reference."""

    baseline: SwingSequenceOrder
    comparison: SwingSequenceOrder


class SwingComparisonCurve(BaseModel):
    """One quantity in both swings on the shared Impact clock."""

    units: str
    baseline: list[float | None] = Field(..., max_length=MAX_CURVE_FRAMES)
    comparison: list[float | None] = Field(..., max_length=MAX_CURVE_FRAMES)
    delta: list[float | None] = Field(..., max_length=MAX_CURVE_FRAMES)
    limit: list[float | None] = Field(
        ..., max_length=MAX_CURVE_FRAMES, description="Combined error of the delta"
    )
    exceeds: list[bool | None] = Field(
        ...,
        max_length=MAX_CURVE_FRAMES,
        description="Shade the difference only where this is true",
    )


class SwingComparisonCurves(BaseModel):
    """Overlaid curves; each swing keeps its own elapsed milliseconds."""

    from_impact_ms: list[float] = Field(..., max_length=MAX_CURVE_FRAMES)
    baseline_elapsed_ms: list[float] = Field(..., max_length=MAX_CURVE_FRAMES)
    comparison_elapsed_ms: list[float] = Field(..., max_length=MAX_CURVE_FRAMES)
    series: dict[str, SwingComparisonCurve] = Field(..., max_length=MAX_CURVE_CHANNELS)


class SwingComparisonReport(BaseModel):
    """Impact-aligned comparison of two reports."""

    kind: Literal["comparison"]
    schema_version: str
    pairing: Literal["swing_change", "shot_type", "averaged_reference"]
    sign: Literal["comparison minus baseline"]
    baseline: SwingComparisonSide
    comparison: SwingComparisonSide
    events: list[SwingComparisonEvent]
    metrics: list[SwingComparisonMetric]
    sequence_order: SwingComparisonOrder | None
    curves: SwingComparisonCurves | None
    notes: list[str]


class SwingPortfolioRequest(BaseModel):
    """A portfolio with every report embedded; file names are refused (#17826)."""

    model_config = ConfigDict(extra="forbid")

    document: dict[str, Any] = Field(..., description="Portfolio document")


class SwingPortfolioPage(BaseModel):
    """Everything one portfolio page shows."""

    kind: Literal["portfolio_page"]
    schema_version: str
    title: str
    reports: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    wrist_labels: dict[str, dict[str, str]]


Vector3 = tuple[float, float, float]


class RateOfClosureRequest(BaseModel):
    """One swing's handle orientations and clubhead path in a z-up world (#18584)."""

    model_config = ConfigDict(extra="forbid")

    times_s: list[float] = Field(..., min_length=3, max_length=MAX_CURVE_FRAMES)
    club_rotations: list[tuple[Vector3, Vector3, Vector3]] | None = Field(
        None,
        max_length=MAX_CURVE_FRAMES,
        description="Handle frame local-to-world matrices (captures)",
    )
    club_quat_wxyz: list[tuple[float, float, float, float]] | None = Field(
        None,
        max_length=MAX_CURVE_FRAMES,
        description="Club body-to-world quaternions (model output)",
    )
    grip_to_head_local: Vector3 = Field(..., description="Unit shaft axis, local")
    clubhead_positions_m: list[Vector3] = Field(..., max_length=MAX_CURVE_FRAMES)
    plane_window_s: tuple[float, float] = Field(
        ..., description="Downswing window for the swing plane fit"
    )
    impact_time_s: float
    handedness: Literal["right", "left"]

    @model_validator(mode="after")
    def _one_orientation(self) -> RateOfClosureRequest:
        if (self.club_rotations is None) == (self.club_quat_wxyz is None):
            raise ValueError("give exactly one of club_rotations and club_quat_wxyz")
        return self


class RateOfClosureImpact(BaseModel):
    """Values at impact; null where the data cannot say."""

    handle_twist_deg_s: float | None
    swing_plane_deg_s: float | None
    closing_deg_s: float | None
    figure_8_closing_deg_s: float | None
    shaft_elevation_deg: float | None
    twist_to_closing_ratio: float | None


class RateOfClosureResponse(BaseModel):
    """Rates in deg/s, positive closing the face; null marks a missing sample."""

    definitions: str
    handle_twist_deg_s: list[float | None]
    swing_plane_deg_s: list[float | None]
    closing_deg_s: list[float | None]
    figure_8_closing_deg_s: list[float | None]
    twist_release_time_s: float | None
    plane_rms_m: float
    at_impact: RateOfClosureImpact
