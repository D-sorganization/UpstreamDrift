"""Deterministic static HTML inspector for CanonicalSwingTrajectory.

Part 2 of the Motion Datasets series (UpstreamDrift#16462). The inspector is
pure: no timestamps, no randomness and no external assets unless the caller
injects them, so two runs over one trajectory are byte-identical. Every
interpolated value is HTML-escaped and the document references nothing off
the local filesystem.
"""

from __future__ import annotations

import html
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.shared.python.motion_datasets.canonical import CanonicalSwingTrajectory

Severity = Literal["error", "warning", "info"]

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}

_CSS = """
body { font-family: system-ui, sans-serif; margin: 2rem; color: #0f172a; }
h1 { font-size: 1.4rem; margin-bottom: 0.25rem; }
h2 { font-size: 1.1rem; margin-top: 1.75rem; border-bottom: 1px solid #cbd5e1; }
table { border-collapse: collapse; margin: 0.5rem 0; }
th, td { text-align: left; padding: 0.2rem 0.75rem 0.2rem 0; }
th { color: #475569; font-weight: 600; }
code, .mono { font-family: ui-monospace, monospace; }
.badge { display: inline-block; margin-right: 0.5rem; padding: 0.1rem 0.5rem;
         border-radius: 0.5rem; background: #e2e8f0; font-size: 0.85rem; }
.finding { margin: 0.25rem 0; }
.finding.warning { color: #92400e; }
.finding.error { color: #991b1b; }
.finding.info { color: #334155; }
.axis { font-size: 10px; fill: #475569; }
.meta { color: #64748b; font-size: 0.85rem; margin-top: 2rem; }
"""


@dataclass(frozen=True)
class InspectFindingV1:
    """One machine-checkable observation about a canonical trajectory."""

    code: str
    severity: Severity
    message: str

    def __post_init__(self) -> None:
        if self.severity not in _SEVERITY_ORDER:
            raise ValueError(f"unknown severity: {self.severity!r}")
        if not self.code.strip():
            raise ValueError("finding code must be non-empty")
        if not self.message.strip():
            raise ValueError("finding message must be non-empty")


def inspect_trajectory(
    trajectory: CanonicalSwingTrajectory,
) -> tuple[InspectFindingV1, ...]:
    """Derive deterministic findings without reading anything off disk."""
    keypoints = trajectory.keypoints
    findings = [
        InspectFindingV1(
            "MDS-I001",
            "info",
            f"{keypoints.time_s.size} keypoint frames at "
            f"{trajectory.keypoint_rate_hz:.1f} Hz across "
            f"{len(keypoints.names)} keypoints over {trajectory.duration_s:.3f} s.",
        ),
        InspectFindingV1(
            "MDS-I002",
            "info",
            f"Canonical SHA-256 {trajectory.canonical_sha256()}.",
        ),
        InspectFindingV1(
            "MDS-I003",
            "info",
            f"Frame {trajectory.frame_id}; all declared stream units are SI.",
        ),
    ]
    if trajectory.force_plates is None:
        findings.append(
            InspectFindingV1(
                "MDS-W001",
                "warning",
                "No force-plate stream; ground reaction cannot be inspected.",
            )
        )
    if keypoints.confidence is None:
        findings.append(
            InspectFindingV1(
                "MDS-W002", "warning", "Keypoint confidence is not recorded."
            )
        )
    else:
        low = int((keypoints.confidence < 0.5).sum())
        if low:
            findings.append(
                InspectFindingV1(
                    "MDS-W003",
                    "warning",
                    f"{low} keypoint samples have confidence below 0.5.",
                )
            )
    if keypoints.time_s[0] > trajectory.events.address_s:
        findings.append(
            InspectFindingV1(
                "MDS-W004",
                "warning",
                "Keypoint stream starts after the address event.",
            )
        )
    return tuple(findings)


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _rows(pairs: list[tuple[str, str]]) -> str:
    return "\n".join(
        f"<tr><th>{_esc(label)}</th><td>{value}</td></tr>" for label, value in pairs
    )


def _identity_rows(trajectory: CanonicalSwingTrajectory) -> list[tuple[str, str]]:
    provenance = trajectory.provenance
    return [
        ("Schema version", f"<code>{_esc(trajectory.schema_version)}</code>"),
        ("Dataset id", f"<code>{_esc(provenance.dataset_id)}</code>"),
        (
            "Frame",
            f"<code>{_esc(trajectory.frame_id)}</code> (Z-up right-handed)",
        ),
        (
            "Canonical SHA-256",
            f'<span class="mono">{trajectory.canonical_sha256()}</span>',
        ),
        ("Native frame", f"<code>{_esc(provenance.native_frame.value)}</code>"),
        (
            "Native units",
            "length <code>"
            + _esc(provenance.native_length_unit.value)
            + "</code>, angle <code>"
            + _esc(provenance.native_angle_unit.value)
            + "</code>, force <code>"
            + _esc(provenance.native_force_unit.value)
            + "</code>",
        ),
        ("Duration", f"{trajectory.duration_s:.3f} s"),
        (
            "Gravity",
            "("
            + ", ".join(f"{value:.5f}" for value in trajectory.gravity_m_s2)
            + ") m/s^2",
        ),
    ]


def _unit_rows(trajectory: CanonicalSwingTrajectory) -> str:
    return "\n".join(
        f"<tr><td>{_esc(channel)}</td><td><code>{_esc(token)}</code></td></tr>"
        for channel, token in sorted(trajectory.units.as_mapping().items())
    )


def _event_rows(trajectory: CanonicalSwingTrajectory) -> str:
    return "\n".join(
        f"<tr><td>{_esc(event.name)}</td><td>{event.time_s:.3f} s</td></tr>"
        for event in trajectory.events.ordered()
    )


def _keypoint_rows(trajectory: CanonicalSwingTrajectory) -> str:
    keypoints = trajectory.keypoints
    heights = keypoints.positions_m[:, :, 2]
    confidence = keypoints.confidence
    rows = []
    for index, name in enumerate(keypoints.names):
        mean_confidence = (
            "n/a" if confidence is None else f"{float(confidence[:, index].mean()):.3f}"
        )
        rows.append(
            f"<tr><td>{_esc(name)}</td><td>{keypoints.time_s.size}</td>"
            f"<td>{float(heights[:, index].min()):.3f}</td>"
            f"<td>{float(heights[:, index].max()):.3f}</td>"
            f"<td>{mean_confidence}</td></tr>"
        )
    return "\n".join(rows)


def _force_plate_section(trajectory: CanonicalSwingTrajectory) -> str:
    force_plates = trajectory.force_plates
    if force_plates is None:
        return "<p>No force-plate stream.</p>"
    rows = []
    for index, name in enumerate(force_plates.names):
        peak = float(abs(force_plates.force_n[:, index, :]).max())
        rows.append(
            f"<tr><td>{_esc(name)}</td><td>{force_plates.time_s.size}</td>"
            f"<td>{peak:.3f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Plate</th><th>Samples</th>"
        "<th>Peak |F| (N)</th></tr></thead><tbody>"
        + "\n".join(rows)
        + "</tbody></table>"
    )


def _svg_plot(trajectory: CanonicalSwingTrajectory) -> str:
    names = trajectory.keypoints.names
    heights = trajectory.keypoints.positions_m[:, :, 2]
    low, high = float(heights.min()), float(heights.max())
    if high - low < 1e-9:
        high = low + 1.0
    width, height = 640.0, 240.0
    left, right, top, bottom = 70.0, 20.0, 20.0, 40.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    def x_at(index: int) -> float:
        return left + (index + 0.5) * plot_w / len(names)

    def y_at(value: float) -> float:
        return top + (high - value) / (high - low) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" '
        'aria-label="Keypoint height ranges">',
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" '
        f'height="{plot_h:.1f}" fill="none" stroke="#94a3b8" />',
        f'<text x="4.0" y="{y_at(high) + 4.0:.1f}" class="axis">{high:.2f} m</text>',
        f'<text x="4.0" y="{y_at(low) + 4.0:.1f}" class="axis">{low:.2f} m</text>',
    ]
    for index, name in enumerate(names):
        x = x_at(index)
        top_y = y_at(float(heights[:, index].max()))
        bottom_y = y_at(float(heights[:, index].min()))
        parts.append(
            f'<line x1="{x:.1f}" y1="{top_y:.1f}" x2="{x:.1f}" y2="{bottom_y:.1f}" '
            'stroke="#0f766e" stroke-width="6" stroke-linecap="round" />'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18.0:.1f}" class="axis" '
            f'text-anchor="middle">{_esc(name)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _finding_list(findings: tuple[InspectFindingV1, ...]) -> str:
    return "\n".join(
        f'<li class="finding {_esc(finding.severity)}">'
        f"<code>{_esc(finding.code)}</code> {_esc(finding.message)}</li>"
        for finding in findings
    )


def render_inspect_html(
    trajectory: CanonicalSwingTrajectory,
    *,
    findings: tuple[InspectFindingV1, ...] | None = None,
    title: str | None = None,
    generated_utc: str | None = None,
) -> str:
    """Render the full inspector document for one canonical trajectory."""
    resolved_findings = inspect_trajectory(trajectory) if findings is None else findings
    page_title = (
        title
        if title is not None
        else (f"Swing inspector -- {trajectory.provenance.dataset_id}")
    )
    timestamp = (
        ""
        if generated_utc is None
        else f'<p class="meta">Generated at <time>{_esc(generated_utc)}</time>.</p>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_esc(page_title)}</title>
<style>{_CSS}</style>
</head>
<body>
<h1>{_esc(page_title)}</h1>
<div>
<span class="badge">SI units</span>
<span class="badge">Z-up right-handed</span>
<span class="badge">{_esc(trajectory.schema_version)}</span>
</div>
<h2>Identity</h2>
<table>{_rows(_identity_rows(trajectory))}</table>
<h2>Stream Units</h2>
<table><thead><tr><th>Channel</th><th>Unit</th></tr></thead>
<tbody>{_unit_rows(trajectory)}</tbody></table>
<h2>Swing Events</h2>
<table><thead><tr><th>Event</th><th>Time</th></tr></thead>
<tbody>{_event_rows(trajectory)}</tbody></table>
<h2>Keypoints</h2>
<table><thead><tr><th>Name</th><th>Frames</th><th>Min Z (m)</th>
<th>Max Z (m)</th><th>Mean confidence</th></tr></thead>
<tbody>{_keypoint_rows(trajectory)}</tbody></table>
<h2>Keypoint Height Ranges</h2>
{_svg_plot(trajectory)}
<h2>Force Plates</h2>
{_force_plate_section(trajectory)}
<h2>Findings</h2>
<ul>{_finding_list(resolved_findings)}</ul>
<p class="meta">Generated by ud-swing inspect.</p>
{timestamp}
</body>
</html>
"""


def write_inspect_html(
    trajectory: CanonicalSwingTrajectory,
    out_path: Path,
    *,
    findings: tuple[InspectFindingV1, ...] | None = None,
    title: str | None = None,
    generated_utc: str | None = None,
) -> Path:
    """Atomically write the inspector document and return the final path."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = render_inspect_html(
        trajectory,
        findings=findings,
        title=title,
        generated_utc=generated_utc,
    )
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return target
