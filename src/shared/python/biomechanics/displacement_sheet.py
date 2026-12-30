"""Script-free paired displacement handout with explicit endpoint sensitivity."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape

from .displacement import Comparison, Reading, Window, compare_position
from .golf_trajectory import GolfMetrics


def _label(value: str, limit: int = 64) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Expected nonblank text up to {limit} characters")
    return escape(value.strip())


def _ms(n: float) -> str:
    digits = 6 if 0 < n < 0.01 else 2
    return f"{n:.{digits}f}".rstrip("0").rstrip(".")


def _bar(reading: Reading, maximum: float) -> str:
    if reading.value_mm is None:
        return ""
    span = ""
    if reading.limits_mm:
        low, high = reading.limits_mm
        span = f'<i class="range" style="left:{low / maximum:.6%};width:{(high - low) / maximum:.6%}"></i>'
    return (
        f'<div class="scale" aria-hidden="true">{span}'
        f'<i class="dot" style="left:{reading.value_mm / maximum:.6%}"></i></div>'
    )


def _row(id_: str, r: Reading, maximum: float) -> str:
    measured = f"{r.value_mm:.1f} mm" if r.value_mm is not None else "Unavailable"
    time = ""
    if r.indices is not None and r.duration_ms is not None:
        time = f"{_ms(r.duration_ms)} ms · {r.indices[0]} → {r.indices[1]}"
    detail = escape(r.reason)
    if r.limits_mm and r.intervals_ms:
        lo, hi = r.limits_mm
        start, end = r.intervals_ms
        detail = f"{lo:.1f}–{hi:.1f} mm · {_ms(start)}–{_ms(end)} ms"
    return (
        f'<div class="row {id_}"><b>{id_}</b><div><strong>{measured}</strong>'
        f'<small>{time}</small></div><div class="plot">{_bar(r, maximum)}'
        f"<small>{detail}</small></div></div>"
    )


def _card(label: str, comparison: Comparison) -> str:
    a, b = comparison.reference, comparison.player
    maximum = (
        max(r.limits_mm[1] if r.limits_mm else r.value_mm or 0 for r in (a, b)) or 1
    )
    return (
        f"<section><header><h2>{label}</h2><b>{comparison.verdict}</b></header>"
        f"{_row('A', a, maximum)}{_row('B', b, maximum)}</section>"
    )


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f0f4f4;color:#142f42;font:16px/1.42 system-ui,sans-serif;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{margin:auto;max-width:880px;background:white;padding:clamp(14px,4vw,38px)}
p,h1,h2{margin:0}
h1{font-size:clamp(24px,4vw,36px);letter-spacing:-.035em;line-height:1.18;margin:8px 0}
h2{font-size:19px}
.kicker{font-size:12px;letter-spacing:.12em;font-weight:bold;text-transform:uppercase;color:#106456}
header{display:flex;gap:6px 20px;flex-wrap:wrap;align-items:center;justify-content:space-between}
.names{display:flex;flex-wrap:wrap;gap:6px 22px;margin:14px 0;font-weight:bold}
.A{--ink:#09635f}.B{--ink:#98401c}
.A,.B{color:var(--ink)}
.explain{margin-bottom:14px}
section{border-top:2px solid #b1c5ca;padding:12px 0 10px;break-inside:avoid}
header b{font-size:14px;border:1px solid #aec4cb;border-radius:5px;padding:3px 8px}
.row{display:grid;grid-template-columns:1.3em minmax(140px,1fr) 2fr;align-items:center;gap:6px;margin-top:10px}
strong{font-size:18px}
small,footer,.explain{display:block;color:#435c68;font-size:14px}
.plot{padding:0 6px;min-width:0}
.scale{position:relative;margin:10px 0;border-top:1px solid #85979f}
.range,.dot{position:absolute}
.range{top:-5px;border:2px solid;height:10px}
.dot{width:14px;height:14px;border:5px solid;border-radius:50%;top:-1px;transform:translate(-50%,-50%)}
.B .dot{border-radius:0;transform:translate(-50%,-50%) rotate(45deg)}
aside{border-left:4px solid #086b65;padding:7px 12px;margin-top:8px;white-space:pre-wrap;break-inside:avoid}
footer{border-top:1px solid #b1c5ca;margin-top:14px;padding-top:12px;break-inside:avoid}
@media screen and (max-width:560px){
.row{grid-template-columns:1.3em minmax(0,1fr)}.plot{grid-column:2}
header{align-items:start;flex-direction:column}.row b{align-self:start}
}
@media print{
@page{margin:12mm}
main{padding:0;max-width:none}body{background:white;font-size:11pt}
h1{font-size:19pt}h2,strong{font-size:12pt}
small,footer,.explain,header b{font-size:9.5pt}
section{padding:9px 0}.row{margin-top:8px}.names{margin:7px 0}
}
"""


def displacement_sheet(
    reference: GolfMetrics,
    player: GolfMetrics,
    window: Window,
    channels: Mapping[str, str],
    *,
    labels: tuple[str, str] = ("Reference", "Player"),
    cue: str = "",
) -> str:
    """Render one to six named observations. Supply only shareable labels and cue.

    Channel keys select measurements. The event name is printed. No source
    identifier, calibration metadata or automatic channel labels are copied.
    """
    if not 1 <= len(channels) <= 6:
        raise ValueError("Select one to six points")
    if not isinstance(labels, tuple) or len(labels) != 2:
        raise ValueError("Supply a pair of clip labels")
    a, b = (_label(s) for s in labels)
    event = _label(window.event)
    note = f"<aside><b>Practice cue</b> · {_label(cue, 320)}</aside>" if cue else ""
    cards = "".join(
        _card(_label(label), compare_position(reference, player, key, window))
        for key, label in channels.items()
    )
    r = window.radius
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>Movement to {event}</title><style>{_STYLE}</style></head>
<body><main>
<p class="kicker">Swing review · 3D displacement</p>
<h1>Movement to {event}</h1>
<p>{_ms(window.before_ms)} ms before the event · tolerance {_ms(window.tolerance_ms)} ms</p>
<div class="names"><span class="A">A · {a}</span><span class="B">B · {b}</span></div>
<p class="explain">The mark shows the straight-line distance between positions.
The box covers shifts of ±{r} sample{"s" if r != 1 else ""} at each end, up to {(2 * r + 1) ** 4} pairings.
Each point has its own scale from zero, shared by A and B.</p>
{cards}
{note}
<footer>Times show the recorded interval. Indices start at zero. Larger throughout
means the ranges stay separate at 0.1 mm display precision. Incomplete rows
cannot establish an ordering. Check point placement, club, calibration and event timing.
This test varies the endpoints only. Neither range measures performance quality.</footer>
</main></body></html>"""
