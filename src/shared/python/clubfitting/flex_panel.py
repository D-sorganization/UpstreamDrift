"""Offline HTML export of the read-only WP7 flex panel."""

import argparse
from html import escape
from pathlib import Path

from src.shared.python.clubfitting.readonly_flex_view import (
    FlexRow,
    FlexView,
    load_flex_view,
)

_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6f7;color:#16314a;font:16px/1.45 system-ui,sans-serif;
 font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1100px;margin:auto;padding:42px 32px}
header,section{display:flex;align-items:center;justify-content:space-between}
header{font-weight:700;letter-spacing:-.5px;border-bottom:1px solid #cedbdd;padding-bottom:22px}
header b{display:flex;align-items:center;gap:10px;font-size:20px}
small,footer,dt,.keys,em{font-size:13px;color:#4c6477;font-weight:500;letter-spacing:0}
section{margin:34px 0 24px;gap:12px}
h1{font-size:34px;letter-spacing:-1.2px;line-height:1.2;margin:0}
section span{background:#d8eee9;color:#11594e;padding:5px 12px;border-radius:6px;
 white-space:nowrap;font-size:14px;font-weight:650}
dl,.row,.keys{display:grid;gap:16px}
dl{background:#15334b;padding:24px 26px;border-radius:12px;
 grid-template-columns:1fr 1.5fr 1.1fr 1fr;margin:0 0 26px}
dt,dl small{color:#bfd4e1}dd{color:white;margin:6px 0 0;font-size:18px;font-weight:600}
small{display:block}
article{border:1px solid #d6e0e4;border-radius:12px;background:white;overflow:hidden}
.row,.keys{grid-template-columns:1.2fr .8fr 1.55fr 1fr .85fr;align-items:center;padding:20px 26px}
.keys{padding-block:14px;background:#e6eef1;font-weight:600}
.row{border-top:1px solid #e0e9ed}
.row b{font-weight:650}
strong{color:#00695c;display:grid;grid-template-columns:minmax(0,9ch) minmax(30px,90px);align-items:center;gap:10px}
i{position:relative;display:inline-block;min-width:20px;flex:1;max-width:88px;
 height:3px;background:#d2e5e1;border-radius:2px}
i:before{content:'';position:absolute;left:calc(5px + (100% - 10px)*var(--x));width:10px;height:10px;
 background:#008271;border-radius:50%;top:50%;transform:translate(-50%,-50%)}
em{display:none;font-style:normal}
footer{margin-top:18px;line-height:1.65}
@media(max-width:760px){
 main{padding:20px 16px}header{padding-bottom:15px}header b{font-size:17px}
 h1{font-size:23px;letter-spacing:-.8px}section{margin:20px 0 16px}
 section span{font-size:12px;padding:4px 7px}
 dl{grid-template-columns:1fr 1.3fr;padding:16px;margin-bottom:16px;gap:12px}
 dd{font-size:15px;margin-top:2px}
 .keys,i{display:none}strong{display:block}
 .row{grid-template-columns:1.2fr 1fr 1fr;gap:6px;padding:12px 14px;font-size:14px}
 .row b{grid-column:span 2;font-size:16px}
 .row>span:nth-child(2){text-align:right;color:#496172}
 em{display:block;font-size:12px}
 footer{margin-top:12px;font-size:12px}
}
"""


def _value(number: float | None, unit: str) -> str:
    return "—" if number is None else escape(f"{number}{unit}")


def _row(row: FlexRow, low: float, high: float) -> str:
    loft = row.delivered_loft_deg
    marker = ""
    if loft is not None and low < high:
        fraction = (loft - low) / (high - low)
        marker = f'<i aria-hidden="true" style="--x:{fraction:.8f}"></i>'
    status = f"<small>{escape(row.status)}</small>" if row.status else ""
    return f"""<div class="row">
    <b>{escape(row.label)}{status}</b><span>{_value(row.cpm, " cpm")}</span>
    <div><em>Delivered Loft</em><strong>{_value(loft, "°")}{marker}</strong></div>
    <span><em>Head Speed</em>{_value(row.head_speed_mph, " mph")}</span>
    <span><em>Carry</em>{_value(row.carry_yd, " yd")}</span></div>"""


def render_flex_panel(view: FlexView) -> str:
    """Export a nonempty snapshot as a self-contained, script-free HTML page."""
    if not isinstance(view, FlexView) or not view.rows:
        raise ValueError("Expected a nonempty flex view")
    angles = [
        r.delivered_loft_deg for r in view.rows if r.delivered_loft_deg is not None
    ]
    low, high = min(angles, default=0.0), max(angles, default=0.0)
    body = "".join(_row(row, low, high) for row in view.rows)
    note = (
        "Replay uses the same input motion for each shaft."
        if view.delivery == "replay"
        else "Adaptive delivery may change the input motion."
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Shaft Flex Comparison</title><style>{_STYLE}</style></head><body><main>
    <header><b><svg width="32" height="26" viewBox="0 0 32 26" aria-hidden="true">
    <path d="M2 23Q5 8 23 3M9 23Q12 11 30 9M16 23Q20 17 30 16"
    fill="none" stroke="#007765" stroke-width="3.5" stroke-linecap="round"/>
    </svg>UpstreamDrift</b><small>Club Fitting · Read Only</small></header>
    <section><h1>Shaft Flex Comparison</h1><span>{len(view.rows)} shaft{"s" if len(view.rows) != 1 else ""}</span></section>
    <dl><div><dt>Default Static Loft</dt><dd>{_value(view.static_loft_deg, "°")}</dd></div>
    <div><dt>Adjustment</dt><dd>{escape(view.adjustment)}
    <small>{escape(view.setting)}</small></dd></div>
    <div><dt>Address Convention</dt><dd>{escape(view.address)}</dd></div>
    <div><dt>Delivery Model</dt><dd>{escape(view.delivery)}</dd></div></dl>
    <article aria-label="Shaft Data"><div class="keys"><span>Flex</span><span>Frequency</span>
    <span>Delivered Loft</span><span>Head Speed</span><span>Carry</span></div>{body}</article>
    <footer>{note} A dash means the value was not recorded.
    <br>{escape(view.disclaimer)}</footer></main></body></html>"""


def main(argv: list[str] | None = None) -> None:
    """Read a v2 comparison and write a new offline document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    page = render_flex_panel(load_flex_view(args.records.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(page)


if __name__ == "__main__":
    main()
