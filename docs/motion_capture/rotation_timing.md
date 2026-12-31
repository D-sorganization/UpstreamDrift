# Rotation Timing

## Coaching Question

When does the middle half of a segment's rotation occur relative to a chosen
event? A peak tells you when the segment moved fastest. A bar in this report
tells you how long it took to accumulate the middle portion of its angular
travel. Move between windows to check whether the conclusion depends on the
chosen boundaries. Use a common definition of the event, segment and signal.

## Create A Local Report

Pass a collection of existing `GolfMetrics` records with a common channel and
event. Choose a scalar angular speed magnitude or a three-component angular
velocity in rad/s. Supply sample times in seconds and zero-based event indices.

```python
from pathlib import Path

from src.shared.python.biomechanics.rotation_timing import rotation_timing, timing_csv
from src.shared.python.biomechanics.rotation_timing_report import timing_html


def export_timing(trials, channel, event):
    rows = [
        rotation_timing(
            trial, channel, event=event, window_ms=window, central_fraction=0.5
        )
        for window in [(-100, 100), (-50, 50), (-150, 0)]
        for trial in trials
    ]
    report = timing_html(
        rows,
        title="When does the club accumulate rotation?",
        note="Event zero is the fastest observed club rotation in each trial.",
        show_travel=True,
    )
    Path("timing.html").write_text(report, encoding="utf-8")
    Path("timing.csv").write_bytes(timing_csv(rows).encode("utf-8"))
```

Use that note only for a club rotation channel with the specified anchor.
A peak can occur before or after ball contact. Give every source a recognizable
display label and verify calibration and mounting. The report includes source
labels, signal definitions, calibration and all numerical results in the
embedded CSV, even when the optional travel column is hidden. Review those
fields before sharing.

## Read the Lanes

- Select one interval. The dashed line marks the event. The horizontal scale
  is shared within each interval. Switching intervals changes the scale.
- With the default central fraction the bar runs from 25% to 75% of total
  angular travel. The dot marks the first time it reaches 50%. A central
  fraction of 0.8 puts the endpoints at 10% and 90%.
- **By event** gives the percentage accumulated through time zero. **Span**
  measures elapsed time between the two endpoints. Times are interpolated.
  Small differences within a sample interval deserve caution.
- Open a sample count to inspect the channel and gap ceiling. Print the
  selected window or download all windows together.

## Measurement and Limits

The calculation takes the vector norm at each timestamp, or accepts an
already nonnegative scalar magnitude. It clips the piecewise linear speed
to the requested boundaries and integrates it with the trapezoidal rule on
the original clock. Between adjacent samples the accumulated area is quadratic.
The inverse uses the first crossing, including the start of a stationary
plateau. Reversals add to travel. It cannot tell you the direction, net
joint rotation, clubface orientation or energy transfer.

By default gaps longer than 1.5 times the median sample interval invalidate
a window. Set `max_gap_ms` explicitly when the recording protocol calls for
another limit. Counts include original timestamps inside the interval.
An invalid bracketing sample can invalidate an otherwise populated window.
A missing value, negative scalar, insufficient coverage or zero motion gives
an explanation and blank measurements. Invalid units, clock or settings raise
an error. No smoothing or gap filling is applied.
