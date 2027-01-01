"""Build the offline fixed-state acceleration comparison for #18158."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from scripts.research.acceleration_ratio_cases import cases

_SOURCE_BLOB = "36320a0fc71f2adef9fcfb92c9f6a1c218f60478"
_EXPLANATIONS = {
    "example": (
        "Article example",
        "The chosen command uses less than the available acceleration capacity. DIR exceeds DCR.",
    ),
    "light": (
        "Lighter input",
        "Quartering the command leaves the input bound unchanged. DIR quadruples while DCR stays fixed.",
    ),
    "limit": (
        "At capacity",
        "The command acts along the strongest input axis at the allowed limit. The two ratios coincide.",
    ),
    "idle": (
        "Zero input",
        "Zero input leaves the full disk available. DIR is undefined because the applied effect is zero.",
    ),
    "unavailable": (
        "Zero capacity",
        "Zero capacity. Only the zero command is admissible. Neither denominator defines a finite ratio.",
    ),
    "weighted": (
        "Reweight y",
        "Tripling the y weight makes y the strongest weighted input direction. The physical vectors have not moved.",
    ),
}


def page() -> str:
    """Render the six declared comparisons with no runtime code or remote assets."""
    rows = cases()
    if [row["id"] for row in rows] != list(_EXPLANATIONS):
        raise ValueError("Mismatch between fixed-state cases and showcase captions")
    env = Environment(
        loader=FileSystemLoader(Path(__file__).resolve().parent),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    return env.get_template("acceleration_ratio_showcase.html.jinja").render(
        rows=rows, captions=_EXPLANATIONS, blob=_SOURCE_BLOB
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Write one self-contained HTML file without replacing an earlier run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args(argv)
    html = page()
    with opts.out.open("x", encoding="utf-8", newline="\n") as output:
        output.write(html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
