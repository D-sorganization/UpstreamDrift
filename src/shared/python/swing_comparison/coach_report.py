"""Offline coaching sheet for existing swing comparisons (#17557).

No signal processing or interpolation. Each time is relative to that swing's
own impact event. Only comparable segment definitions share a plot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from html import escape
from typing import TypedDict

from typing_extensions import Unpack  # noqa: UP035 - py3.10 (#18565)

from .metrics import KINEMATIC_SEGMENTS, ComparisonReport, SwingMetrics


class CoachOptions(TypedDict, total=False):
    """Optional display labels, focus order and plain-text practice cue."""

    reference: str
    player: str
    segments: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class _Row:
    label: str
    a: float | None
    b: float | None
    detail: str


_PROXIES = {
    "trunk_back_markers": "Back Markers",
    "shoulder_line": "Shoulder Line",
}
_DETAILS = {
    "pelvis": "Yaw",
    "lead_arm": "Arm Direction · Left-Side Proxy",
    "club": "Shaft Direction",
}


def _text(value: str, name: str, limit: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be text")
    if (name != "note" and not value.strip()) or len(value) > limit:
        raise ValueError(f"{name} must be nonblank and at most {limit} characters")
    return escape(value.strip())


def _offset(metrics: SwingMetrics, impact_s: float, segment: str) -> float | None:
    # Missing channels may yield a zero-speed placeholder at the top.
    speed = metrics.peak_speed(segment)
    offset = (metrics.peak_time(segment) - impact_s) * 1000
    if not math.isfinite(speed) or speed <= 0 or not math.isfinite(offset):
        return None
    return offset


def _row(report: ComparisonReport, segment: str) -> _Row:
    label = segment.replace("_", " ").title()
    first, second = report.metrics_a, report.metrics_b
    if segment == "thorax":
        proxy_a = _PROXIES.get(first.kinematic_sequence.thorax_proxy)
        proxy_b = _PROXIES.get(second.kinematic_sequence.thorax_proxy)
        if not proxy_a or not proxy_b:
            return _Row(label, None, None, "Thorax Proxy Unavailable")
        if proxy_a != proxy_b:
            reason = f"Different Thorax Proxies · A {proxy_a} / B {proxy_b}"
            return _Row(label, None, None, reason)
        detail = f"Yaw · {proxy_a}"
    else:
        detail = _DETAILS[segment]
    return _Row(
        label,
        _offset(first, report.motion_a_events.impact_time, segment),
        _offset(second, report.motion_b_events.impact_time, segment),
        detail,
    )


def _ms(value: float | None) -> str:
    if value is None:
        return "No Reliable Peak"
    rounded = round(value)
    return f"{rounded:+d} ms" if rounded else "0 ms"


def _plot(row: _Row, extent: float) -> str:
    marks = []
    for series, value in (("a", row.a), ("b", row.b)):
        if value is not None:
            x = 50 + 50 * value / extent
            marks.append(f'<i class="peak {series}" style="left:{x:.4f}%"></i>')
    delta = None if row.a is None or row.b is None else row.b - row.a
    return f"""
    <article>
      <div><h3>{row.label}</h3><small>{row.detail}</small></div>
      <div class="track" aria-hidden="true">{"".join(marks)}</div>
      <div class="values">
        <span><b class="a">A</b> {_ms(row.a)}</span>
        <span><b class="b">B</b> {_ms(row.b)}</span>
      </div>
      <div><small>B − A</small><div class="difference">{_ms(delta) if delta is not None else "—"}</div></div>
    </article>"""


def _tempo(series: str, label: str, metrics: SwingMetrics) -> str:
    tempo = metrics.tempo
    back, down = tempo.backswing_time, tempo.downswing_time
    ratio = tempo.tempo_ratio
    if not all(math.isfinite(n) and n > 0 for n in (back, down, ratio)):
        body = "Tempo Unavailable"
    else:
        body = f"""
        <strong>{ratio:.2f} <small>to 1</small></strong>
        <div class="split" aria-hidden="true">
          <i style="width:{100 * back / (back + down):.4f}%"></i>
        </div>
        <div class="times"><span>Backswing {back:.3f} s</span>
          <span>Downswing {down:.3f} s</span></div>"""
    return (
        f'<section class="{series}"><h2>{series.upper()} · {label}</h2>{body}</section>'
    )


_STYLE = """
:root{--paper:#f2f5f7;--panel:white;--ink:#122b3d;--muted:#455d6c;
--line:#cad5dc;--a:#006a72;--b:#a14016;color-scheme:light}
@media screen and (prefers-color-scheme:dark){
:root{--paper:#0e1823;--panel:#162532;--ink:#f1f7ff;--muted:#b3c7d6;
--line:#41576a;--a:#54e0d2;--b:#ffb16b;color-scheme:dark}}
*{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);font:16px/1.4 system-ui,sans-serif;
font-variant-numeric:tabular-nums;margin:0;overflow-wrap:anywhere}
main{max-width:1050px;margin:auto;padding:clamp(14px,4vw,42px)}
h1,h2,h3,p{margin:0}h1{font-size:clamp(1.6rem,5vw,2.5rem);letter-spacing:-.035em}
h2{font-size:1.1rem}h3{font-size:1rem}small,footer,.axis,.times{font-size:.82rem;color:var(--muted)}
header small{text-transform:uppercase;letter-spacing:.13em;font-weight:700}
.pair,.times,.axis{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
.pair,.plot,aside{margin:18px 0}
section,.plot,aside{padding:20px;border-radius:14px;background:var(--panel);border:1px solid var(--line)}
section{flex:1 1 300px;min-width:0;border-top:4px solid currentColor}
.a{color:var(--a)}.b{color:var(--b)}
strong{font-size:2rem;display:block;color:var(--ink)}
.split{display:flex;height:7px;background:var(--line);border-radius:6px;overflow:hidden;margin:10px 0}
.split i{background:currentColor}
article,.head{display:grid;align-items:center;grid-template-columns:21% 1fr 19% 10%;gap:16px;padding:12px 0}
article{border-top:1px solid var(--line);break-inside:avoid}
.axis{grid-column:2;gap:0}.axis span{flex:1}.axis span:last-child{text-align:right}
.track{height:42px;position:relative;border-inline:1px solid var(--line);
background:linear-gradient(transparent 49%,var(--line) 49% 51%,transparent 51%)}
.track:before{content:"";position:absolute;inset:0 50% 0 auto;border-left:1px dashed var(--muted)}
.peak{position:absolute;transform:translate(-50%,-50%);width:12px;height:12px;
border:3px solid currentColor}
.peak.a{border-radius:50%;top:26%}.peak.b{top:74%;transform:translate(-50%,-50%) rotate(45deg)}
.values{display:grid;font-size:.9rem}.values b{margin-right:4px}.difference{font-weight:700}
aside p{white-space:pre-wrap}footer{max-width:90ch}
@media screen and (max-width:780px){
article,.head{grid-template-columns:1fr auto;gap:8px}
.track,.axis{grid-column:1/-1}.track{grid-row:2}.values{grid-row:3;grid-column:1/-1;display:flex;gap:14px}
article>div:last-child{grid-column:2;grid-row:1;text-align:right}
section,.plot,aside{padding:14px}}
@media print{body{background:white;font-size:10pt;print-color-adjust:exact}
main{padding:0}.pair{flex-wrap:nowrap}section,.plot,aside{padding:10px}
article,.head{gap:10px;padding:7px 0}.difference{white-space:nowrap}
article,.head{grid-template-columns:21% 1fr 20% 13%}aside,footer{break-inside:avoid}}
"""


def comparison_to_html(
    report: ComparisonReport, **options: Unpack[CoachOptions]
) -> str:
    """Render one self-contained, printable sheet without changing either swing.

    Requires a comparison, nonempty unique focus segments and plain text.
    The zero line is each swing's impact estimate. Positive differences mean
    later relative to impact. No conclusion about quality or cause is drawn.
    """
    if not isinstance(report, ComparisonReport):
        raise TypeError("report must be a ComparisonReport")
    if set(options).difference(CoachOptions.__annotations__):
        raise TypeError("Unknown coaching sheet option")
    segments = options.get("segments", KINEMATIC_SEGMENTS)
    if (
        not isinstance(segments, tuple)
        or not segments
        or any(name not in KINEMATIC_SEGMENTS for name in segments)
        or len(set(segments)) != len(segments)
    ):
        raise ValueError("segments must be a nonempty tuple of unique segment names")
    reference = _text(options.get("reference", "Reference"), "reference", 80)
    player = _text(options.get("player", "Player"), "player", 80)
    cue = _text(options.get("note", ""), "note", 600)
    note = f"<aside><h2>Practice Note</h2><p>{cue}</p></aside>" if cue else ""
    rows = [_row(report, name) for name in segments]
    offsets = [abs(n) for row in rows for n in (row.a, row.b) if n is not None]
    extent = (math.floor(max(offsets, default=0) / 50) + 1) * 50
    plots = "".join(_plot(row, extent) for row in rows)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Swing Comparison</title><style>{_STYLE}</style></head>
<body><main>
<header><small>UpstreamDrift · Swing Comparison</small><h1>Tempo and Peak Timing</h1></header>
<div class="pair">{_tempo("a", reference, report.metrics_a)}
{_tempo("b", player, report.metrics_b)}</div>
<div class="plot">
<h2>Peak Angular Speed Timing</h2>
<p>Each swing is aligned to its own estimated impact. Positive B − A means later.</p>
<div class="head"><div class="axis" aria-hidden="true">
<span>−{extent} ms<br>Before Impact</span><b>0<br>Impact</b>
<span>+{extent} ms<br>After Impact</span></div></div>
{plots}
<small>○ A · {reference} &nbsp; ◇ B · {player}</small></div>
{note}
<footer>Times are rounded to milliseconds after subtraction. Resolution depends on
the source sampling rate and event detection. A missing or zero-speed signal
has no reliable peak time. Compare like clubs, handedness and capture methods.
A single reference does not define a target range.</footer>
</main></body></html>"""
