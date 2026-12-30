# Compare Repeated Swings With a Reference

Use this report to ask when a player's repeated trials spread out and how one
reference moves through that interval. Choose distinct attempts from the same
player, club, intent and measurement setup. A reference can be a prior session
or a licensed exemplar. Keep it out of the attempt list. The caller chooses
the trials and is responsible for their independence.

## Make a Session Report

With a reference and a list of player recordings, each represented as
`GolfMetrics`, choose one common scalar channel and event key. For example,
if every recording includes `club_speed` and an indexed `impact` event, run

```python
from pathlib import Path

from src.shared.python.biomechanics.swing_band import swing_band
from src.shared.python.biomechanics.swing_band_plot import band_html

band = swing_band(
    reference,
    attempts,
    channel="club_speed",
    event="impact",
    window_ms=(-350, 100),
)
page = band_html(
    band,
    reference_label="Previous session · driver",
    note="Same club and sensor. Inspect the approach to impact.",
)
Path("session.html").write_text(page, encoding="utf-8")
Path("session.csv").write_text(band.to_csv(), encoding="utf-8")
```

Open the HTML locally. Hide or show a series in the legend, drag to pan,
or use the toolbar for horizontal zoom and reset. Hover over either panel
to see the same timing, values, coverage and maximum sampling discrepancy.
Use the CSV for exact numeric analysis. The HTML contains the plotted data,
labels and comments. Review both exports before sharing.

## Read the Band

- Zero is each recording's own event index. The horizontal axis preserves
  elapsed milliseconds on the reference grid. The optional window must
  include zero and at least two reference instants.
- Each trial supplies its closest timestamp, earlier on a tie. The sample
  must be finite, within half its recording's median sampling interval and
  inside the recorded range. One nanosecond of round-off is allowed.
  Missing samples stay missing. A slow camera's sample may be selected for
  more than one reference instant. No values are interpolated.
- The solid line is the player median. Shading spans the 25th through 75th
  percentiles using NumPy's linear quantile method. These are pointwise
  summaries. The curve need not describe any one swing. The dashed line is
  a single reference and cannot establish a professional range.
- The lower plot counts contributing attempts. By default every trial must
  contribute. Set `min_count` between three and the number of trials to
  allow partial coverage. Check the count because the contributing group
  can change. Long reference clock jumps above 1.5 median sample intervals
  break the plotted lines and shading.
- CSV columns are `time_ms`, `reference`, `count`, `max_skew_ms`, `q25`,
  `median` and `q75`. Blanks indicate unavailable values. Timing skew
  measures the largest absolute distance to a contributing sample. Event
  detection error and calibration uncertainty require separate review.
  Keep the report with the CSV for the measurement definition and units.

## Check the Measurement First

All recordings must share the channel key, unit, definition, coordinate
frame and world frame. Confirm sensor placement, calibration, handedness,
filtering and event detection separately. Avoid linear quartiles on angles
that wrap through a discontinuity. Choose a continuous scalar or establish
a common unwrapping convention before analysis. A peak-speed event can be
used for timing studies when contact is unknown. Label that event explicitly.
