"""Offline HTML report: ranked table plus relative links to local media."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from pathlib import Path
from urllib.parse import quote

from .summary import Difference

_STYLE = (
    "body{font-family:sans-serif;margin:1rem;background:#111;color:#eee}"
    "table{border-collapse:collapse}td,th{border:1px solid #555;padding:4px 8px}"
    "img,video{max-width:100%}.wide{overflow-x:auto}"
)
_HEADINGS = (
    "Rank",
    "Part",
    "Quantity",
    "Axis",
    "Subject vs Reference",
    "Peak Difference",
    "Nearest Event",
    "Score",
    "Notes",
)


def _words(text: str) -> str:
    return text.replace("_", " ").title()


def _row(number: int, row: Difference) -> str:
    notes = ["estimated"] if row.estimated else []
    if not row.determinable:
        notes.append("combined load, not separable")
    cells = (
        str(number),
        _words(row.name),
        _words(row.quantity),
        row.axis,
        row.cue,
        f"{row.peak_difference:+.3g} {row.unit}",
        _words(row.event),
        f"{row.score:.1f}",
        ", ".join(notes),
    )
    return "<tr>" + "".join(f"<td>{escape(c)}</td>" for c in cells) + "</tr>"


def _media(path: Path, out: Path) -> str:
    source = quote(path.relative_to(out).as_posix())
    tag = (
        f'<video controls src="{source}"></video>'
        if path.suffix == ".mp4"
        else f'<img loading="lazy" src="{source}">'
    )
    return f"<figure>{tag}<figcaption>{escape(path.stem)}</figcaption></figure>"


def write_page(
    out: Path,
    rows: Sequence[Difference],
    limits: Sequence[str],
    folders: Sequence[str],
) -> Path:
    """Write ``out/report.html`` embedding the PNG and MP4 files of ``folders``."""
    head = "".join(f"<th>{escape(h)}</th>" for h in _HEADINGS)
    body = "".join(_row(i, r) for i, r in enumerate(rows, 1))
    sections = "".join(
        f"<h2>{escape(_words(folder))}</h2>"
        + "".join(
            _media(path, out)
            for path in sorted((out / folder).glob("*"))
            if path.suffix in (".png", ".mp4")
        )
        for folder in folders
    )
    items = "".join(f"<li>{escape(limit)}</li>" for limit in limits)
    path = out / "report.html"
    path.write_text(
        '<!doctype html><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Swing Comparison Report</title><style>{_STYLE}</style>"
        "<h1>Swing Comparison Report</h1>"
        "<p>Model-derived estimates. Differences are body-size normalised; "
        "score is RMS difference over RMS uncertainty.</p>"
        "<h2>Ranked Characteristic Differences</h2>"
        f'<div class="wide"><table><tr>{head}</tr>{body}</table></div>'
        f"<h2>Limits</h2><ul>{items}</ul>{sections}",
        encoding="utf-8",
    )
    return path
