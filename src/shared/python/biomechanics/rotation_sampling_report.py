"""Write one local HTML or CSV rotation sampling study from two golf trajectories."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections.abc import Sequence
from pathlib import Path

from .golf_trajectory import golf_trajectory_from_dict
from .rotation_sampling import ClockStudy, Difference, compare, study_clock

_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f7f6;color:#122f3f;
font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(94%,800px);margin:18px auto}h1,h2,p{margin:0}
h1{font-size:clamp(26px,5vw,36px);letter-spacing:-.03em;line-height:1.16}
h2{font-size:18px;margin-bottom:6px}section,header{padding:16px;border-radius:10px;
margin:12px 0;break-inside:avoid;background:#fff;border:1px solid #c6d6db}
header{background:#113141;color:white}p{margin-top:8px}header p:first-child{
color:#92edd9;margin:0 0 4px;font-weight:650}strong{color:#076451}
.axis{display:flex;justify-content:space-between;font-size:14px}
.track{position:relative;height:38px;background:#e9f0f3;margin:8px 5px}
.track:before{content:"";position:absolute;inset:0 0 0 50%;border-left:2px solid #3b5965}
.track b{position:absolute;top:24px;height:9px;min-width:3px;background:#007565}
.track i{position:absolute;top:6px;width:14px;height:14px;background:#113141;
border:2px solid white;transform:translateX(-50%) rotate(45deg)}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:right;padding:7px 3px;border-bottom:1px solid #c6d6db}
th:first-child,td:first-child{text-align:left}caption{font-weight:bold;text-align:left}
details{margin-top:8px}summary{cursor:pointer;color:#005747;font-weight:600;padding:10px 0}
@media(max-width:440px){table{font-size:12px}section,header{padding:11px}}
@media print{body{background:white;font-size:12px}*{print-color-adjust:exact}
main{margin:auto}tr,caption{break-inside:avoid}caption{break-after:avoid}
h1{font-size:23px}h2{font-size:15px}header,section{margin:5px 0;padding:7px 10px}
.track{margin:4px}.axis,table{font-size:11px}summary{padding:4px 0}
th,td{padding:3px}p{margin-top:4px}details:not([open]){display:none}}
"""


def _time(ms: float | None) -> str:
    if ms is None:
        return "Unavailable"
    rounded = round(ms, 2)
    return "0.00 ms" if not rounded else f"{rounded:+.2f} ms".replace("-", "−")


def _range_card(
    title: str, difference: Difference, original: float | None, scale: float
) -> str:
    """Show the native point and the complete interval on one symmetric scale."""
    low, high = difference.low, difference.high
    caption = "Unavailable"
    marks = ""
    if low is not None and high is not None:
        caption = f"{_time(low)} to {_time(high)}"
        left = 50 + 50 * low / scale
        width = 50 * (high - low) / scale
        marks += (
            f'<b style="left:min({left:.4f}%,calc(100% - 3px));width:{width:.4f}%"></b>'
        )
    if original is not None:
        marks += f'<i style="left:{50 + 50 * original / scale:.4f}%"></i>'
    return f"""<section><h2>{title}</h2>
<strong>{caption}</strong> · {difference.valid} of {difference.total} pairs
<div aria-hidden="true"><div class="track">{marks}</div>
<div class="axis"><span>−{scale:g} ms</span><span>Same</span><span>+{scale:g} ms</span></div></div>
</section>"""


def _offsets(name: str, clock: ClockStudy) -> str:
    def cell(v: float | None) -> str:
        return _time(v) if v is not None else "—"

    rows = "".join(
        f'<tr><th scope="row">{i}</th><td>{cell(row.fixed_ms)}</td>'
        f"<td>{cell(row.redetected_ms)}</td><td>{cell(row.shift_ms)}</td></tr>"
        for i, row in enumerate(clock.phases)
    )
    return f"""<table><caption>{name} · {clock.native_hz} Hz · Frame {clock.anchor}</caption>
<thead><tr><th>Offset</th><th>Fixed</th><th>New</th><th>Peak Shift</th></tr></thead>
<tbody>{rows}</tbody></table>"""


def sampling_html(a: ClockStudy, b: ClockStudy) -> str:
    """Render numeric observations only, without source identifiers or scripts."""
    held = compare(a, b, redetect=False)
    moved = compare(a, b, redetect=True)
    native = (
        None
        if a.native_ms is None or b.native_ms is None
        else b.native_ms - a.native_ms
    )
    values = (native, held.low, held.high, moved.low, moved.high)
    scale = max(
        1, math.ceil(max((abs(v) for v in values if v is not None), default=0.0))
    )
    mode = (
        f"Shared rate {a.rate_hz} Hz"
        if a.rate_hz is not None
        else f"Keep 1 in {len(a.phases)} · A {a.retained_hz:g} Hz · B {b.retained_hz:g} Hz"
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Club Rotation Timing</title><style>{_STYLE}</style></head>
<body><main><header><p>{a.lead_ms:g} ms before the anchor · {mode}</p>
<h1>Club Rotation Timing</h1>
<p>When did the club reach half its angular travel? Positive differences mean
swing B reached halfway later in its own window.</p></header>
<h2>Original Difference · B − A</h2><strong>{_time(native)}</strong>
<p>Reference A · {a.native_hz} Hz · Frame {a.anchor} · {_time(a.native_ms)}<br>
Swing B · {b.native_hz} Hz · Frame {b.anchor} · {_time(b.native_ms)}</p>
<p>The diamond marks the original difference. The bar below spans the valid differences
across all ways of choosing the first retained pose. Only complete windows contribute.</p>
{_range_card("Hold Frame Time", held, native, scale)}
{_range_card("Find Peak Again", moved, native, scale)}
<p>Hold the selected frame time, or use the fastest retained rotation within
50 ms either side. Keep timing differences smaller than a sample in perspective.
One retained sample spans {1000 / a.retained_hz:.2f} ms in A and {1000 / b.retained_hz:.2f} ms in B.</p>
<p>Frame loss can change a peak. These ranges measure sensitivity to sampling.
They cannot establish impact, sensor agreement or player ability.</p>
<details><summary>Inspect Individual Offsets</summary>
<p>Frames and offsets start at zero. Offset zero keeps the chosen frame.
Fixed and New show halfway times relative to their own anchors.
Peak Shift measures the new peak relative to the original frame. A dash means unavailable.</p>
{_offsets("Reference A", a)}{_offsets("Swing B", b)}</details></main></body></html>"""


def sampling_csv(a: ClockStudy, b: ClockStudy) -> str:
    """Write separate rows per grid, preserving gaps and avoiding a quadratic export."""
    compare(a, b, redetect=False)
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(
        [
            "role",
            "native_hz",
            "frame",
            "shared_hz",
            "keep_every",
            "retained_hz",
            "lead_ms",
            "offset_samples",
            "native_half_ms",
            "fixed_half_ms",
            "new_half_ms",
            "peak_shift_ms",
        ]
    )
    for role, study in (("reference", a), ("swing", b)):
        for index, row in enumerate(study.phases):
            writer.writerow(
                [
                    role,
                    study.native_hz,
                    study.anchor,
                    study.rate_hz,
                    len(study.phases),
                    study.retained_hz,
                    f"{study.lead_ms:g}",
                    index,
                    study.native_ms,
                    row.fixed_ms,
                    row.redetected_ms,
                    row.shift_ms,
                ]
            )
    return out.getvalue()


def main(argv: Sequence[str] | None = None) -> int:
    """Produce an explicitly named, new local file only after both studies succeed."""
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ["reference", "swing"]:
        parser.add_argument(f"--{role}", type=Path, required=True)
        parser.add_argument(
            f"--{role}-frame", type=int, required=True, help="Zero-based source frame"
        )
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--hz", type=int, help="Common integer rate (default 120 Hz)")
    sampling.add_argument(
        "--keep-every", type=int, help="Retain every Nth sample on each native clock"
    )
    parser.add_argument("--lead-ms", type=float, default=75)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.hz is None and args.keep_every is None:
        args.hz = 120
    output: Path = args.output
    render = {".csv": sampling_csv, ".html": sampling_html}.get(output.suffix.lower())
    if render is None:
        parser.error("Choose an .html or .csv output")

    def load(path: Path, frame: int) -> ClockStudy:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return study_clock(
            golf_trajectory_from_dict(payload),
            frame,
            args.hz,
            args.lead_ms,
            keep_every=args.keep_every,
        )

    try:
        text = render(
            load(args.reference, args.reference_frame),
            load(args.swing, args.swing_frame),
        )
        with output.open("x", encoding="utf-8", newline="") as out:
            out.write(text)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
