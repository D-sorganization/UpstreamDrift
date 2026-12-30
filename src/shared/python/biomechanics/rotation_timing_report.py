"""Standalone, printable timing lanes for angular travel over explicit windows."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from html import escape

from .rotation_timing import RotationTiming, timing_csv

_STYLE = """
*{box-sizing:border-box}
body{background:#f1f5f6;color:#132b3d;margin:0;font:15px/1.45 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:clamp(12px,3vw,32px);overflow-wrap:anywhere}
header{border-top:4px solid #147568;padding:16px 0}
small{color:#11675e;letter-spacing:.14em;font-weight:750;text-transform:uppercase}
h1{font-size:clamp(26px,4vw,40px);letter-spacing:-.04em;line-height:1.12;margin:10px 0}
h2{font-size:18px;margin:6px 0}
p{margin:6px 0;max-width:90ch;color:#435b6e}
a{color:#145e6d;text-underline-offset:3px}
input{width:1px;height:1px;position:absolute;opacity:0}
label{display:inline-flex;align-items:center;min-height:44px;border:1px solid #8ba1ad;
border-radius:8px;padding:6px 12px;margin:0 6px 8px 0;background:white;cursor:pointer;font-weight:600}
input:focus-visible+label{outline:3px solid #db7c19;outline-offset:2px}
input:checked+label{background:#123c4c;color:white;border-color:#123c4c}
section{display:none;margin-top:12px;border-radius:12px;background:white;padding:clamp(10px,2vw,22px)}
article{border-top:1px solid #c4d2da;display:grid;
grid-template-columns:minmax(112px,1.1fr) minmax(0,2.5fr) minmax(204px,1.75fr);
align-items:center;gap:14px;padding:14px 0;break-inside:avoid}
article:first-of-type{margin-top:16px}
article b{display:block}
article span,summary,.axis,footer,.detail{font-size:13px;color:#485f70}
article svg{display:block;width:100%;height:42px}
section,footer{font-variant-numeric:tabular-nums}
.axis,.values{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px}
.values div{min-width:60px}
.values strong{font-size:16px}
.values div:first-child strong{color:#075e57}
summary{cursor:pointer;padding:6px 0}
.missing{grid-column:span 2;color:#7b420c}
footer{margin:16px 0}
@media(max-width:780px){
article{grid-template-columns:1fr;gap:6px}.missing{grid-column:auto}
.values{justify-content:flex-start;gap:8px 18px}.values strong{font-size:15px}
}
@media print{
body{background:white;font-size:10pt}main{max-width:none;padding:0}header{padding:8px 0}
input,label,.actions,details{display:none}section{padding:0}article{padding:8px 0;gap:8px;
grid-template-columns:1fr 2.4fr 2fr}.missing{grid-column:span 2}
.values strong{font-size:10pt}.values div{min-width:40px}
article span,.axis,footer,.detail{font-size:8pt}article svg{height:32px}
h1{font-size:22pt}footer{margin-top:8px}
}
"""


def _signed(value: float) -> str:
    """Use typographic signs and avoid signed zero at display precision."""
    number = round(value, 1) or 0.0
    return ("+" if number > 0 else "") + f"{number:.1f}".replace("-", "−")


def _window(a: float, b: float) -> str:
    """Label both limits relative to the selected event."""
    return f"{_signed(a)} to {_signed(b)} ms"


def _lane(row: RotationTiming, travel: bool) -> str:
    """Scale the band and halfway marker to the same fixed time domain."""

    def position(t: float) -> float:
        return 3 + 94 * (t - row.start_ms) / (row.end_ms - row.start_ms)

    a, t, b = row.early_ms, row.middle_ms, row.late_ms
    share, span = row.fraction_at_event, row.span_ms
    if a is None or t is None or b is None or span is None or share is None:
        return (
            f'<p class="missing">{escape(row.reason or "Measurement unavailable")}</p>'
        )
    left, mid, right, anchor = map(position, (a, t, b, 0.0))
    description = f"First crossings {_signed(a)}, {_signed(t)} and {_signed(b)} ms"
    totals = ""
    if travel and row.total_deg is not None:
        totals = f"<div><span>Travel (°)</span><b>{row.total_deg:.1f}</b></div>"
    return f"""
    <div>
    <svg role="img" aria-label="{description}" xmlns="http://www.w3.org/2000/svg">
      <title>{description}</title>
      <path d="M0 21h2000" stroke="#d7e0e4" stroke-width="2"/>
      <line x1="{left}%" x2="{right}%" y1="21" y2="21" stroke="#158074" stroke-width="10" stroke-linecap="round"/>
      <line x1="{anchor}%" x2="{anchor}%" y1="0" y2="42" stroke="#8f4c0c" stroke-width="2" stroke-dasharray="4 3"/>
      <circle cx="{mid}%" cy="21" r="7" fill="#123c4c" stroke="white" stroke-width="2"/>
    </svg>
    <div class="axis"><span>{_signed(row.start_ms)} ms</span><span>{_signed(row.end_ms)} ms</span></div>
    </div>
    <div><div class="values">
      <div><span>Halfway</span><b><strong>{_signed(t)} ms</strong></b></div>
      <div><span>Span</span><b>{span:.1f} ms</b></div>
      <div><span>By event</span><b>{100 * share:.1f}%</b></div>
      {totals}
    </div><div class="detail">{_window(a, b)}</div></div>"""


def _section(key: int, rows: Sequence[RotationTiming], travel: bool) -> str:
    """Display original definitions in a disclosure and preserve unavailable rows."""
    first = rows[0]
    subtitle = f"Middle {100 * first.central_fraction:g}% · {_window(first.start_ms, first.end_ms)}"
    body = []
    for row in rows:
        body.append(f"""
        <article>
        <div><b>{escape(row.source)}</b><span>{escape(row.label)}</span>
        <br><span>{row.cadence_ms:.2f} ms/sample</span>
        <details><summary>{row.samples} samples</summary>
        <div class="detail">{escape(row.definition)} · {escape(row.frame)} · {escape(row.mode)} · rad/s
        <br>Calibration · {escape(row.calibration)}
        <br>Gap limit {row.max_gap_ms:.2f} ms</div>
        </details></div>
        {_lane(row, travel)}
        </article>""")
    return f"""<section id="panel{key}" aria-label="{subtitle}"><h2>{subtitle}</h2>
    <p>The bar spans the middle {100 * first.central_fraction:g}% of each trial’s angular travel.
    The dot marks halfway. The dashed line marks the event at 0 ms.</p>
    {"".join(body)}</section>"""


def timing_html(
    results: Sequence[RotationTiming],
    *,
    title: str = "Rotation timing",
    note: str = "",
    show_travel: bool = False,
) -> str:
    """Group comparable clocks into selectable, script-free time windows.

    The caller selects meaningful channels and states any differences in the
    note. Exported CSV retains every window and its full-precision totals.
    """
    if not results:
        raise ValueError("Choose at least one rotation timing result")
    first = results[0]
    windows: dict[tuple[float, float], list[RotationTiming]] = {}
    for row in results:
        if row.event != first.event:
            raise ValueError("Choose one common event definition")
        if row.central_fraction != first.central_fraction:
            raise ValueError("Choose one central fraction")
        windows.setdefault((row.start_ms, row.end_ms), []).append(row)
    controls = []
    panels = []
    styles = []
    for i, ((a, b), group) in enumerate(windows.items()):
        checked = " checked" if i == 0 else ""
        controls.append(
            f'<input type="radio" name="window" id="w{i}" aria-controls="panel{i}"{checked}><label for="w{i}">{_window(a, b)}</label>'
        )
        panels.append(_section(i, group, show_travel))
        styles.append(f"#w{i}:checked ~ #panel{i}{{display:block}}")
    payload = base64.b64encode(timing_csv(results).encode()).decode("ascii")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
    <title>{escape(title)}</title><style>{_STYLE}{"".join(styles)}</style></head>
    <body><main><header><small>Rotation timing · {escape(first.event)}</small>
    <h1>{escape(title)}</h1><p>{escape(note)}</p></header>
    {"".join(controls)}{"".join(panels)}
    <footer><p>Angular travel integrates speed magnitude within the selected window. Direction is discarded.
    By event gives the fraction accumulated by 0 ms. Times use the first crossing between samples. Sample intervals are medians.
    Differences smaller than a sample interval need particular care.</p>
    <p class="actions">Open sample counts for definitions and gap limits. Print the selected window or
    <a download="rotation-timing.csv" href="data:text/csv;base64,{payload}">download all windows as CSV</a>.</p></footer>
    </main></body></html>"""
