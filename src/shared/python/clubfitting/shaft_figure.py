"""A headless 16:9 shaft dock for a sealed EI profile and optional live samples."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, NamedTuple

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .shaft_fit_record import FLEX_CLASSES, FlexClass, ShaftFitRecord
from .shaft_visuals import ShaftFrame, Vec

if TYPE_CHECKING:
    from src.shared.python.club_fitting.rigid_twin_comparison import (
        RigidTwinComparisonResult,
    )

_FLEX = dict(
    zip(FLEX_CLASSES, ("X-Stiff", "Stiff", "Regular", "Senior / Soft"), strict=True)
)
_HEIGHT = 0.28


class _Ink(NamedTuple):
    ground: str
    text: str
    soft: str
    rule: str
    lead: str
    droop: str
    kick: str


_NAVY = _Ink(
    "#0B1B2B", "#F6FAFC", "#B3C9D9", "#30485C", "#5CE3CE", "#B6BCFF", "#FFC264"
)
_PAPER = _Ink(
    "#FFFFFF", "#102339", "#394F60", "#D6DFE5", "#006D64", "#54449F", "#984600"
)


def _curvature(a: Vec, b: Vec, c: Vec) -> float:
    """Signed inverse circumradius for three stations projected onto along/lead."""
    x, y = b[0] - a[0], b[1] - a[1]
    u, v = c[0] - b[0], c[1] - b[1]
    cross = x * v - y * u
    if abs(cross) <= 4 * math.ulp(max(abs(x * v), abs(y * u))):
        return 0.0
    denominator = math.hypot(x, y) * math.hypot(u, v) * math.hypot(x + u, y + v)
    if not denominator or not math.isfinite(2 * cross / denominator):
        raise ValueError("Shaft samples cannot resolve finite curvature")
    return 2 * cross / denominator


def _check_impact(impact: Mapping[FlexClass, RigidTwinComparisonResult]) -> None:
    from src.shared.python.club_fitting.rigid_twin_comparison import (
        MAX_LOFT_TOL_DEG,
        RigidTwinComparisonResult,
    )

    if not isinstance(impact, Mapping) or set(impact) != set(FLEX_CLASSES):
        raise ValueError("Impact comparison requires all four flex classes")
    hashes = set()
    for row in impact.values():
        if (
            not isinstance(row, RigidTwinComparisonResult)
            or row.physical_loft_verified is not True
        ):
            raise ValueError("Expected a verified rigid-twin result")
        measured = (
            row.rigid_twin_speed_delta_mps,
            row.delivered_loft_deg,
            row.expected_physical_loft_deg,
            row.loft_residual_deg,
        )
        if (
            not all(type(v) in (int, float) and math.isfinite(v) for v in measured)
            or abs(row.loft_residual_deg) > MAX_LOFT_TOL_DEG
            or not math.isclose(
                row.delivered_loft_deg - row.expected_physical_loft_deg,
                row.loft_residual_deg,
                abs_tol=1e-10,
            )
            or not re.fullmatch("[a-f0-9]{64}", row.grip_history_sha256)
        ):
            raise ValueError("Inconsistent impact comparison")
        hashes.add(row.grip_history_sha256)
    if len(hashes) != 1:
        raise ValueError("All four comparisons must share the same grip history")


class _Dock:
    """All layout coordinates are fractions of the full frame."""

    def __init__(self, ink: _Ink):
        self.ink = ink
        self.fig = Figure(
            figsize=(16, 9), dpi=120, facecolor="none" if ink == _NAVY else ink.ground
        )
        self.rect(0, 0, 1, _HEIGHT, ink.ground)
        self.rect(0, _HEIGHT - 0.002, 1, 0.002, ink.rule)
        self.rect(0, _HEIGHT - 0.002, 0.224, 0.002, ink.lead)
        self.divider(0.224)

    def rect(
        self, x: float, y: float, w: float, h: float, color: str, alpha: float = 1
    ) -> None:
        """Add a rectangle positioned and sized in full-frame fractions."""
        self.fig.add_artist(
            Rectangle(
                (x, y),
                w,
                h,
                facecolor=color,
                alpha=alpha,
                transform=self.fig.transFigure,
                lw=0,
                zorder=-1,
            )
        )

    def divider(self, x: float) -> None:
        """Draw a vertical rule within the measurement dock at frame fraction x."""
        self.rect(x, 0.024, 0.0008, 0.232, self.ink.rule)

    def label(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 12,
        color: str | None = None,
        *,
        right: bool = False,
        bold: bool = False,
    ) -> None:
        """Place styled text at full-frame coordinates with optional right alignment."""
        self.fig.text(
            x,
            y,
            text,
            color=color or self.ink.text,
            fontsize=size,
            family="DejaVu Sans",
            fontweight="bold" if bold else "normal",
            va="center",
            ha="right" if right else "left",
        )

    def profile(self, record: ShaftFitRecord, cpm: float | None) -> None:
        """Show the flex class, supplied CPM, and mean EI for each shaft zone."""
        ink = self.ink
        self.label(0.022, 0.244, "SHAFT FLEX", 11, ink.lead, bold=True)
        frequency = "CPM  —" if cpm is None else f"{cpm:g} CPM"
        self.label(0.203, 0.244, frequency, 12, ink.soft, right=True, bold=True)
        self.label(0.021, 0.193, _FLEX[record.flex_class], 23, bold=True)
        self.label(0.022, 0.142, "Mean EI (N·m²)", 11.5, ink.soft)
        zones = record.zone_summary
        values = zones.butt_nm2, zones.mid_nm2, zones.tip_nm2
        for i, (name, value) in enumerate(
            zip(("Butt", "Mid", "Tip"), values, strict=True)
        ):
            y = 0.105 - 0.036 * i
            self.label(0.022, y, name, 11.5)
            self.rect(0.061, y - 0.004, 0.094, 0.008, ink.rule)
            self.rect(0.061, y - 0.004, 0.094 * value / max(values), 0.008, ink.lead)
            self.label(0.203, y, f"{value:.1f}", 12.5, right=True, bold=True)

    def chart(
        self,
        left: float,
        width: float,
        span: tuple[float, float],
        bound: float,
        *,
        signed: bool = True,
    ) -> Axes:
        """Return dock axes spanning stations in metres with a marked zero line."""
        ink = self.ink
        ax = self.fig.add_axes((left, 0.066, width, 0.136), frameon=False)
        start, end = span
        ticks = [start + (end - start) * i / 4 for i in range(5)]
        ax.set_xticks(ticks, [f"{v:.2f}" for v in ticks])
        ax.set_xlim(start, end)
        low = -bound if signed else 0.0
        levels = (low, (low + bound) / 2, bound)
        ax.set_yticks(levels, [f"{v:g}" for v in levels])
        ax.set_ylim(low, bound)
        ax.tick_params(length=0, pad=5, labelsize=10, labelcolor=ink.soft)
        ax.tick_params(axis="x", pad=10)
        ax.set_xlabel("Station (m)", fontsize=10.5, labelpad=3, color=ink.soft)
        ax.set_axisbelow(True)
        ax.grid(True, color=ink.rule, linewidth=0.7)
        ax.axhline(0, color=ink.soft, linewidth=1, label="Zero", zorder=1)
        return ax

    def static_chart(self, record: ShaftFitRecord) -> None:
        """Plot the sealed EI profile and label the absence of motion measurements."""
        curve, ink = record.ei_profile, self.ink
        x, y = curve.stations_m, curve.ei_nm2
        self.label(0.246, 0.244, "Flexural Rigidity (N·m²)", bold=True)
        self.label(
            0.974,
            0.244,
            "Profile Only   ·   Motion Unavailable",
            11,
            ink.soft,
            right=True,
        )
        ax = self.chart(
            0.274, 0.694, (x[0], x[-1]), math.ceil(max(y) * 1.08), signed=False
        )
        ax.fill_between(x, y, color=ink.lead, alpha=0.1)
        ax.plot(x, y, color=ink.lead, marker="o", lw=2.5, label="EI", clip_on=False)

    def curvature(self, frame: ShaftFrame) -> None:
        """Plot signed lead curvature and mark its largest nonzero magnitude."""
        points, ink = frame.points_m, self.ink
        self.label(0.244, 0.244, "Lead Curvature (m⁻¹)", bold=True)
        x = [point[0] for point in points[1:-1]]
        y = [
            _curvature(a, b, c)
            for a, b, c in zip(points[:-2], points[1:-1], points[2:], strict=True)
        ]
        if not y:
            self.label(
                0.244, 0.138, "Curvature needs at least three stations.", 12, ink.soft
            )
            return
        peak = max(range(len(y)), key=lambda i: abs(y[i]))
        bound = max(0.5, math.ceil(abs(y[peak]) * 2.2) / 2)
        ax = self.chart(0.275, 0.282, (0, points[-1][0]), bound)
        ax.fill_between(x, y, color=ink.lead, alpha=0.14)
        ax.plot(
            x, y, color=ink.lead, marker="o", markersize=3, lw=2.4, label="Curvature"
        )
        if y[peak]:
            station, value = x[peak], y[peak]
            self.label(
                0.561,
                0.244,
                f"Kick at {station:.2f} m",
                11.5,
                ink.kick,
                right=True,
                bold=True,
            )
            ax.vlines(station, 0, value, color=ink.kick, lw=1.3, linestyles="--")
            ax.plot(
                station,
                value,
                "o",
                color=ink.kick,
                markersize=9,
                markeredgecolor=ink.ground,
                markeredgewidth=1.5,
                label="Kick Point",
            )

    def readings(self, frame: ShaftFrame) -> None:
        """Display the frame event, signed tip offsets in mm, and closure in degrees."""
        ink = self.ink
        self.divider(0.581)
        self.divider(0.734)
        event = (
            "Tip Motion"
            if frame.event is None
            else frame.event.replace("_", " ").title()
        )
        self.label(0.599, 0.244, event, 12, ink.lead, bold=True)
        _, lead, droop = frame.points_m[-1]
        rows = (
            ("Lead", lead * 1000, " mm"),
            ("Droop", droop * 1000, " mm"),
            ("Closure", frame.closure_deg, "°"),
        )
        for i, (name, value, unit) in enumerate(rows):
            y = 0.181 - 0.065 * i
            if i:
                self.rect(0.599, y + 0.032, 0.116, 0.001, ink.rule)
            self.label(0.599, y, name, 11.5, ink.soft)
            self.label(0.716, y, f"{value:+.1f}{unit}", 14, right=True, bold=True)

    def bend(self, frame: ShaftFrame) -> None:
        """Plot signed lead and droop displacement in mm against shaft station."""
        ink = self.ink
        self.label(0.753, 0.244, "Bend (mm)", bold=True)
        self.label(0.897, 0.244, "━ Lead", 11, ink.lead, right=True, bold=True)
        self.label(0.974, 0.244, "┄ Droop", 11, ink.droop, right=True, bold=True)
        x, y, z = zip(*frame.points_m, strict=True)
        lead, droop = [v * 1000 for v in y], [v * 1000 for v in z]
        largest = max(abs(v) for v in (*lead, *droop))
        bound = max(80, 20 * math.ceil(largest * 1.1 / 20))
        ax = self.chart(0.778, 0.19, (0, x[-1]), bound)
        ax.plot(x, lead, color=ink.lead, lw=2.5, label="Lead")
        ax.plot(x, droop, color=ink.droop, lw=2.2, ls="--", label="Droop")

    def comparison(
        self, selected: FlexClass, impact: Mapping[FlexClass, RigidTwinComparisonResult]
    ) -> None:
        """Tabulate matched-twin speed deltas and loft, highlighting the selected flex."""
        ink = self.ink
        self.label(0.753, 0.244, "Impact vs Rigid Twin", bold=True)
        for x, name in ((0.753, "Flex"), (0.916, "Δ Speed (m/s)"), (0.975, "Loft (°)")):
            self.label(x, 0.198, name, 10.5, ink.soft, right=name != "Flex")
        for i, key in enumerate(FLEX_CLASSES):
            y = 0.156 - 0.039 * i
            row, active = impact[key], key == selected
            color = ink.lead if active else ink.text
            if active:
                self.rect(0.746, y - 0.018, 0.236, 0.036, ink.lead, alpha=0.12)
            self.label(0.753, y, _FLEX[key], 11.5, color, bold=active)
            self.label(
                0.916,
                y,
                f"{row.rigid_twin_speed_delta_mps:+.2f}",
                12,
                color,
                right=True,
                bold=active,
            )
            self.label(
                0.975,
                y,
                f"{row.delivered_loft_deg:.1f}",
                12,
                color,
                right=True,
                bold=active,
            )


def shaft_figure(
    record: ShaftFitRecord,
    *,
    style: Literal["broadcast-alpha", "print"] = "broadcast-alpha",
    frame: ShaftFrame | None = None,
    cpm: float | None = None,
    impact: Mapping[FlexClass, RigidTwinComparisonResult] | None = None,
) -> Figure:
    """Return a fresh 16:9 Figure with measurements confined to the lower 28%.

    The sealed profile supplies EI only. Frequencies and kinematics have no
    defaults. The kick marker is the first largest absolute nonzero curvature
    at an interior station, with positive curvature toward positive lead.
    Only a first-contact sample can display the four matched-twin results.
    """
    if style not in ("broadcast-alpha", "print") or not isinstance(
        record, ShaftFitRecord
    ):
        raise ValueError("Expected a sealed shaft record and supported style")
    record = ShaftFitRecord.from_dict(record.to_dict())
    if cpm is not None and (
        type(cpm) not in (int, float) or cpm <= 0 or not math.isfinite(cpm)
    ):
        raise ValueError("CPM must be a positive finite frequency")
    if frame is not None and not isinstance(frame, ShaftFrame):
        raise ValueError("Expected a measured ShaftFrame")
    if impact is not None:
        _check_impact(impact)
    dock = _Dock(_NAVY if style == "broadcast-alpha" else _PAPER)
    dock.profile(record, cpm)
    if frame is None:
        dock.static_chart(record)
    else:
        dock.curvature(frame)
        dock.readings(frame)
        if frame.event == "first_contact" and impact is not None:
            dock.comparison(record.flex_class, impact)
        else:
            dock.bend(frame)
    return dock.fig
