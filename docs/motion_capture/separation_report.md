# Comparing Trunk and Shoulder Separation

Use this report when a player's rotation looks different depending on which line
you draw across their upper body. Each row follows one recording. Read the
circle for upper trunk minus pelvis and the triangle for shoulder girdle minus
pelvis. Equal or nearly equal markers separate vertically for visibility. Only
the horizontal position encodes the angle.

## Build a Session Report

Choose a reference and one or more trials recorded with comparable marker
placements, handedness and event detection. Give each recording a unique name.
For each recording, pass its own world Z-up marker positions in metres, sample
times in seconds and matching `SwingEvents`. Using `max_gap_s=0` disables gap
filling. To use existing turn metrics, pass them directly to `TurnTrial`.

```python
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages

from src.shared.python.swing_comparison.separation_plot import separation_pages
from src.shared.python.swing_comparison.separation_report import (
    TurnTrial,
    compare_separation,
)
from src.shared.python.swing_comparison.turn import marker_turn_lines


def trial(name, points, seconds, events):
    turns = marker_turn_lines(points, seconds, events, max_gap_s=0)
    return TurnTrial(name, turns, events)


def save_session(reference, players):
    with PdfPages("turn-comparison.pdf") as pdf:
        for event in ("top", "impact", "finish"):
            report = compare_separation(reference, players, event=event)
            Path(f"turn-{event}.json").write_text(report.to_json(), encoding="utf-8")
            for figure in separation_pages(report, page_size=10):
                pdf.savefig(figure)
```

Use `address` for a zero-baseline check. Each figure also supports
`figure.savefig("page.svg")` or PNG. The page size accepts 1–18 player rows.
The reference repeats above each page and the common scale covers the entire
session at that event. Use row numbers to match shortened labels to full names
in the ordered JSON export. Keep identifiable exports private.

## Interpreting Differences

- The last two columns subtract the reference from each player for the same
  method. Bold pairs have opposite signs after rounding to one decimal. Even
  small differences can switch direction. This is a measurement choice, with
  no claim of statistical significance, fault or performance target.
- The session summary includes only complete pairs with matching named
  landmarks for both methods and pelvis. The last median uses each swing's
  shoulder result minus its trunk result. The reference stays outside all
  medians. For a single recording, that difference is independent of pelvis turn.
- A mismatch keeps available angles visible. For example, top-of-shoulder
  markers can replace back-of-shoulder markers when the preferred pair has too
  little coverage. JSON records the actual marker names, zero-based sample,
  time, reasons and full-precision values. Missing values serialize as `null`.
- An asterisk flags interpolation anywhere on the three source lines. Its
  count totals filled marker samples across the trial. It cannot identify
  which event frames were filled. The report never fills additional gaps.
- The angles are horizontal projections relative to address, positive during
  a clockwise backswing viewed from above. The shoulder line includes movement
  of the shoulder girdle. Matching marker names cannot verify placement or
  anatomical equivalence. Impact is a supplied event estimate. No ball contact,
  peak stretch or three-dimensional joint rotation is inferred.

## Further Reading

[An evaluation of common X-factor methods](https://pubmed.ncbi.nlm.nih.gov/23463985/)
and [a study of X-factor calculation validity](https://pubmed.ncbi.nlm.nih.gov/24245049/)
give context for keeping methods distinct. These studies use their own models
and do not validate this implementation.
