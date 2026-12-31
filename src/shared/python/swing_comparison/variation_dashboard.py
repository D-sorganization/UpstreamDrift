"""Script-free comparison sheet for the validated v1 CLI selection (#17879)."""

from html import escape
from math import isclose, isfinite
from typing import Any

from pydantic import BaseModel, ConfigDict, PositiveFloat

from .variation import SwingVariationBundle as Bundle

_FLOOR = 1e-9
_COLORS = [
    "#1758ad",
    "#b43b07",
    "#007664",
    "#763db5",
    "#ae2061",
    "#526b07",
    "#93412f",
    "#176f89",
    "#4b3585",
    "#925900",
    "#0c543b",
    "#9d206f",
    "#3d6077",
    "#642317",
    "#567040",
    "#353748",
]


class _References(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    baseline: str
    ratios: dict[str, list[PositiveFloat | None]]


def _same_path(base: Bundle, run: Bundle) -> bool:
    """Match WP-7's uniform body clock and trajectory, allowing a different shaft response."""
    a, b = base.samples, run.samples
    if not (a and b and a[0].loads and b[0].loads):
        return False
    if not (
        len(a) == len(b)
        and base.arc_length_scale == run.arc_length_scale == 1.0
        and base.source == run.source
        and base.top_index == run.top_index
        and base.impact_index == run.impact_index
    ):
        return False
    return all(
        x.body_q == y.body_q
        and isclose(x.phase, y.phase, abs_tol=1e-12)
        and isclose(
            (x.time_s - a[0].time_s) / (a[-1].time_s - a[0].time_s),
            (y.time_s - b[0].time_s) / (b[-1].time_s - b[0].time_s),
            abs_tol=1e-12,
        )
        for x, y in zip(a, b, strict=True)
    )


def _references(
    data: bytes | None, selected: list[Bundle]
) -> dict[str, list[float | None]]:
    if data is None:
        return {}
    try:
        refs = _References.model_validate_json(data)
    except ValueError as exc:
        raise ValueError("Invalid reference file or ratio") from exc
    base = selected[0]
    variants = {s.bundle_id: s for s in selected[1:]}
    if refs.baseline != base.bundle_id or not refs.ratios.keys() <= variants.keys():
        raise ValueError("Invalid reference selection")
    for key, row in refs.ratios.items():
        if (
            not _same_path(base, variants[key])
            or len(row) != base.samples[0].dimensions()[2]
        ):
            raise ValueError("Invalid reference path or torque count")
    return refs.ratios


def _row(
    label: str, values: list[float | None], refs: list[float | None] | None = None
) -> str:
    base = values[0]
    cells = []
    for i, value in enumerate(values):
        ratio = "n/a"
        if value is not None and base is not None and base > _FLOOR:
            ratio = f"{value / base:.3f}×"
        if refs and (ref := refs[i]) is not None:
            if (
                value is None
                or base is None
                or base <= _FLOOR
                or not isfinite(base * ref)
            ):
                raise ValueError("Invalid reference for unavailable or near-zero peak")
            ratio += f"<small>α² {ref:.3f}× · Δ {value - base * ref:+.3f} N m</small>"
        cells.append(
            f"<td>{value:.5g} <b>{ratio}</b></td>"
            if value is not None
            else "<td>n/a</td>"
        )
    return f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>'


def _table(
    selected: list[Bundle],
    runs: list[dict[str, Any]],
    refs: dict[str, list[float | None]],
) -> str:
    heads, arcs = [], []
    for i, s in enumerate(selected):
        failure = (
            f"<small>no data — solver failed · {escape(s.failure_reason)}</small>"
            if s.failure_reason
            else ""
        )
        heads.append(
            f'<th scope="col"><i style="background:{_COLORS[i]}"></i>{escape(s.bundle_id)}'
            f'<small class="{s.validity.value}">{s.validity.value}</small>{failure}</th>'
        )
        arcs.append(f"<td>{s.arc_length_scale:g}×</td>")
    rows = [_row("Clubhead Speed · mph", [s.achieved_chs_mph for s in selected])]
    for name, channels, diagnostic in [
        ("Peak Joint Torque · N m", [r["peak_abs_torque_nm"] for r in runs], True),
        (
            "Peak Shaft q · SI",
            [
                [
                    max(map(abs, axis))
                    for axis in zip(*(f.shaft_q or () for f in s.samples), strict=True)
                ]
                for s in selected
            ],
            False,
        ),
    ]:
        for j in range(max(len(c or []) for c in channels)):
            ratios = (
                [
                    refs[s.bundle_id][j] if s.bundle_id in refs else None
                    for s in selected
                ]
                if diagnostic
                else None
            )
            rows.append(
                _row(f"{name} [{j}]", [c[j] if c else None for c in channels], ratios)
            )
    return f"""<div class="scroll" tabindex="0"><table>
<thead><tr><th scope="col">Measure</th>{"".join(heads)}</tr></thead>
<tbody><tr><th scope="row">Requested Arc</th>{"".join(arcs)}</tr>{"".join(rows)}</tbody></table></div>"""


def _landmarks(bundle: Bundle, key: str, j: int, axis: str) -> dict[float, float]:
    """Restore native extrema, endpoints and events lost between grid samples."""
    frames = bundle.samples
    ys = [getattr(f.loads if key == "joint_torques_nm" else f, key)[j] for f in frames]
    keep = {
        0,
        -1,
        bundle.top_index,
        bundle.impact_index,
        ys.index(min(ys)),
        ys.index(max(ys)),
    }
    return {
        (
            frames[i].phase if axis == "phase" else frames[i].time_s - frames[0].time_s
        ): ys[i]
        for i in keep
        if i is not None
    }


def _plot(
    data: dict[str, Any],
    selected: list[Bundle],
    key: str,
    j: int,
    label: str,
    axis: str,
) -> str:
    grid = data[axis]
    group = "by_phase" if axis == "phase" else "by_time"
    paths = []
    values = [0.0]
    for i, run in enumerate(data["runs"]):
        channel = (run[group] or {}).get(key)
        if channel:
            aligned = {
                x: row[j]
                for x, row in zip(grid, channel, strict=True)
                if row is not None
            }
            aligned.update(_landmarks(selected[i], key, j, axis))
            points = sorted(aligned.items())
            paths.append((i, run, points))
            values.extend(y for _, y in points)
    low, high = min(values), max(values)
    if low == high:
        low, high = -1.0, 1.0

    def x_pos(x: float) -> float:
        return 55 + 318 * (x / grid[-1])

    def y_pos(y: float) -> float:
        return 18 + 124 * ((high - y) / (high - low))

    def tick(x: float) -> str:
        return f"{100 * x:g}%" if axis == "phase" else f"{x:g} s"

    lines = []
    for i, run, points in paths:
        coords = " ".join(f"{x_pos(x):.2f},{y_pos(y):.2f}" for x, y in points)
        lines.append(
            f'<g stroke="{_COLORS[i]}"><title>{escape(run["bundle_id"])}</title>'
        )
        for event in ("top", "impact"):
            x = run[event][axis]
            lines.append(
                f'<path class="{event}" d="M{x_pos(x):.2f} 16v128"><title>{event.title()} · {tick(x)}</title></path>'
            )
        lines.append(f'<polyline points="{coords}"/></g>')
    return f"""<figure><figcaption>{label} [{j}]</figcaption>
<svg viewBox="0 0 390 176" role="img" aria-label="{label} [{j}] by {axis}">
<path stroke="#d5dee4" d="M55 18H373 M55 142H373 M55 {y_pos(0):.2f}H373"/>
<text x="2" y="22">{high:.3g}</text><text x="2" y="146">{low:.3g}</text>
<text x="55" y="166">{tick(0)}</text><text x="373" y="166" text-anchor="end">{tick(grid[-1])}</text>
{"".join(lines)}</svg></figure>"""


_STYLE = """
*{box-sizing:border-box}body{margin:clamp(12px,4vw,56px) auto;padding:0 3%;max-width:1350px;color:#183348;
background:#f3f6f8;font:15px/1.5 system-ui;font-variant-numeric:tabular-nums}
p{overflow-wrap:anywhere}h1,h2{letter-spacing:-.03em;margin:.6em 0 .2em}p{margin:.4em 0 1em;color:#42576a}
mark{position:sticky;top:8px;z-index:2;padding:.3em .7em;background:#ffe49b;color:#5b3600;font-weight:bold;border-radius:4px}
.scroll{overflow:auto}table,figure{background:white;border:1px solid #d5dee4;border-radius:10px}
table{width:100%;border-spacing:0;text-align:right}th,td{border-bottom:1px solid #e2eaf0;padding:12px}
th{min-width:186px;max-width:260px;overflow-wrap:anywhere}tr>:first-child{text-align:left;position:sticky;left:0;background:#e8eff3}
i{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:7px}small{display:block;color:#42576a}
th small[class]{padding:1px 5px;border-radius:5px;background:#eef3f7;margin:3px 0;font-weight:600}
.dynamically_consistent{color:#006451}.model_dependent{color:#6c3a9a}.solver_failed{color:#aa3212}
b{color:#16598b;margin-left:.5em}.legend{display:flex;gap:6px 22px;flex-wrap:wrap;margin:1em 0;overflow-wrap:anywhere}
label{cursor:pointer;padding:6px 10px;border-radius:4px;margin-right:1em}
input:checked+label{background:#183348;color:white}
section{display:none;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr))}
#phase:checked~.phase,#time:checked~.time{display:grid}
figure{margin:0;padding:10px;break-inside:avoid}figcaption{font-weight:600;padding-left:5px}
svg{width:100%;display:block}text{font-size:13px;fill:#42576a}polyline{fill:none;stroke-width:2.2}
.top{stroke-dasharray:4 3}.top,.impact{opacity:.7;stroke-width:1.4}
@media(max-width:600px){th:first-child{min-width:124px}th,td{padding:8px}table{font-size:14px}}
@media print{body{margin:0}.scroll{overflow:visible}th{min-width:0}table{font-size:10px}mark{position:fixed;top:0;right:0}}
"""


def render_sheet(
    data: dict[str, Any], selected: list[Bundle], references: bytes | None
) -> str:
    """Render an ordered compare result. No additional solver or physics assumptions."""
    runs = data["runs"]
    if not 2 <= len(selected) <= len(_COLORS) or [r["bundle_id"] for r in runs] != [
        s.bundle_id for s in selected
    ]:
        raise ValueError("Require matched comparison and original bundles")
    table = _table(selected, runs, _references(references, selected))
    stamp = "<mark>FIXTURE DATA</mark>" if any(r["watermark"] for r in runs) else ""
    legend = "".join(
        f'<span><i style="background:{_COLORS[i]}"></i>{escape(s.bundle_id)}</span>'
        for i, s in enumerate(selected)
        if s.samples
    )
    charts = []
    for mode, axis in (("phase", "phase"), ("time", "time_s")):
        plots: list[str] = []
        for key, label in [
            ("joint_torques_nm", "Joint Torque · N m"),
            ("shaft_q", "Shaft q · SI"),
            ("body_q", "Body q · SI"),
        ]:
            channels = [(r["by_phase"] or {}).get(key) for r in runs]
            count = max((len(c[0]) for c in channels if c), default=0)
            plots.extend(
                _plot(data, selected, key, j, label, axis) for j in range(count)
            )
        charts.append(f'<section class="{mode}">{"".join(plots)}</section>')
    motion = (
        f"""<h2>Aligned Motion</h2><p>Dashed lines mark the top. Solid lines mark impact. Coordinates follow model order in m or rad.</p>
<input type="radio" id="phase" name="axis" checked><label for="phase">Phase</label>
<input type="radio" id="time" name="axis"><label for="time">Elapsed Time</label>
<div class="legend">{legend}</div>{"".join(charts)}"""
        if legend
        else ""
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Swing Variation Comparison</title><style>{_STYLE}</style></head><body>
{stamp}<h1>Swing Variation Comparison</h1>
<p>Ratios use <strong>{escape(selected[0].bundle_id)}</strong> as baseline. Clubhead speed is measured at pre-contact impact.
Arc scales refer to the grip-center backswing.</p>
{table}<p>Peaks use absolute values from the original samples. α² is a same-path diagnostic. Δ is measured minus reference peak.
Grip wrench and ground reaction force are unavailable in v1.</p>
{motion}</body></html>"""
