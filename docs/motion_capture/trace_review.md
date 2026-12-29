# Comparing Two Biomechanical Traces

In **Biomechanics Explorer**, expand **Compare Two Swings**. Choose A as the
reference and B as the player. Use two swings of the same handedness and
club type. Confirm calibration and check how the events were identified.
Start with a single full swing, then narrow to ±100 ms for a closer look.

## Local Inputs

Save each recorded trajectory with its event indices and calibration.
The comparison reads the result of the existing metrics exporter.

```python
import json
from pathlib import Path

from src.shared.python.biomechanics.golf_trajectory import compute_golf_metrics

metrics = compute_golf_metrics(trajectory)
Path("reference.json").write_text(
    json.dumps(metrics.to_dict(), allow_nan=False), encoding="utf-8"
)
```

Select two files up to 16 MiB each. Their contents remain in the browser.
**Clear Clips** drops both selections and resets the plot. Loading a
replacement resets the comparison. No account or server is needed for the
comparison itself.

## Reading the Plot

- Choose a named event shared by both exports. Impact is selected when
  available. The event index in each recording sets its own zero. The
  horizontal scale retains the original elapsed milliseconds.
- The vertical scale fits the selected window. Only scalar channels with
  matching keys, units, definitions, frames, world frames and conventions
  are offered. The source and calibration appear below the plot.
- A uses a solid line and a round cursor marker. B uses a dashed line
  and a square marker. Drag across the graph or move the slider. With
  the slider focused, the left and right arrows step by reference samples.
  **To Event** restores zero.
- Compare the times beneath the readings. When sample rates differ,
  the nearest readings may be several milliseconds apart. Halfway between
  two samples, the cursor uses the earlier one, even at a gap. B − A uses
  the original measurements. Missing values break the line and suppress
  the difference. The viewer never extends the first or last sample.
- Every channel needs a value per timestamp. Include explicit nulls for
  missing scalar observations. The viewer cannot identify an omitted row
  from timestamps alone. It accepts 2–100,000 increasing times in seconds.
  Event indices start at zero.

## Read Two Channels Together

With two compatible scalar channels, choose **Plot Two Channels** below
the time chart. For example, choose a right elbow angle under **Channel**
and a left elbow angle under **Vertical Channel**. Check the landmark
order and angle convention before interpreting flexion.

- The horizontal coordinate is the time chart's measurement. The vertical
  coordinate is the second measurement from **the same row** in that
  recording. Both clips share the plot limits. **Equal Axis Scales** uses
  the same limits on X and Y when the units match. Turn it off to inspect
  small excursions. Axis scaling changes the apparent slope.
- Tap near a path to inspect an actual sample on both plots. At overlapping
  points, the closest time to the cursor wins a distance tie. Step with
  **Previous A Sample** or **Next A Sample** to resolve a crossing. Each
  clip shows its own nearest time and a sample number starting at one.
- Rings mark the selected event where both values exist. The arrows show
  order along the trace. Their spacing depends on the drawing scale and
  cannot indicate speed. Turn off **Show Direction** for a clean outline.
- Missing either value breaks the path. **Connect Steps Up To** limits
  how far apart consecutive measurements may be before the path breaks.
  For 60 Hz video, 20 ms joins consecutive frames and splits a skipped
  frame. The setting affects the paired chart only. Choose a shorter
  window for more than 12,000 samples per clip.

Try the same clip in both slots. With the clocks aligned, the two paths
should coincide. Mark one left elbow reading as null in a copy and load
it in B. At that sample the right elbow reading remains on the time plot.
The paired plot should show a gap for B while A is unchanged. A loop in
this plot alone cannot establish which joint drove the motion.

## Threshold Span Bands (Python API)

The browser **Event Bands** panel documented under **How Wide Is the Peak?** below is
already shipped (merged in #17746 for #17745). `measure_threshold_spans` in
`src/shared/python/swing_comparison/threshold_spans.py` is its standalone Python
counterpart and shares the same defaults (`50, 75, 90, 95%` and a `10 ms` maximum
interval) and inclusive boundary tolerances.

How far before and after a marked sample did consecutive samples stay at or above a fraction
of that sample's own reading? A rolling mean answers a different question, and the highest
sample alone cannot show how narrow a peak was.

Each band is `fraction * marked reading` for a fraction in (0, 1], so bands of the same
fraction share one scale even when the swings differ in amplitude or sample rate. The
marked sample is a reference, never an assumed peak, so a taller neighbour stays inside. A
walk that hits a missing value, an excessive interval, the selected window or the record's
end is **unresolved**: its width is a lower bound, a lone mark carries no duration.

### Repeatable Synthetic Exercise

```python
from src.shared.python.swing_comparison import threshold_spans as spans

values = [1.0, 4.0, 9.0, 12.0, 9.0, 4.0, 1.0]
times = [index * 0.01 for index in range(len(values))]
for band in spans.measure_threshold_spans(values, times, 3):
    print(band.fraction, band.before.duration_s, band.after.duration_s)
```

Halve every reading and the widths are unchanged, because each band divides by the
marked reading of its own recording. Pass `max_span_s=0.005` for stop reasons.

## Verification

Run `npm run test:run -- traceReview BiomechanicsExplorer` from `ui`.
Compare an export against itself. Shift only the recording start time.
The difference at the selected event should still be zero.

## How Wide Is the Peak?

Open **Event Bands** above the plot. Select a nonnegative signal such as
speed. Choose a marked peak in **Align At** to study peak width. Each
recording has its own threshold, set to 50, 75, 90 or 95 percent of its
positive event reading. Choosing impact instead measures a band around
the impact reading, even when the fastest sample occurs later.

A solid bar spans the first and last consecutive qualifying samples
around zero. The bars share a clock scale across all four choices.
Dashed ends reach the neighboring samples below the threshold. The
crossing time is unknown. A missing sample, a window or recording edge
or a step larger than **Maximum Interval** stops that side of the search.
One qualifying sample leaves the span unresolved. Check the edge notes
before comparing widths. A higher sampling rate alone can change the
result.

### Try Two Sample Rates

Make two JSON files from this synthetic example. In the second file,
replace the times with `[0, 0.01, 0.02, 0.03, 0.04, 0.05]`.

```json
{
  "times": [0, 0.005, 0.01, 0.015, 0.02, 0.025],
  "events": { "peak": 2 },
  "channels": {
    "speed": {
      "unit": "m/s",
      "definition": "Speed",
      "frame": "lab",
      "values": [2, 5, 10, 9, 6, 4]
    }
  },
  "provenance": {
    "source": "Synthetic",
    "calibration_id": "demo",
    "world_frame": "lab",
    "convention": "SI"
  }
}
```

At the default 10 ms interval limit, choose **50%**. Both recordings
include four samples, spanning 15 ms on A and 30 ms on B. At **90%**
two samples remain on each clock. Set the interval limit to 5 ms.
The second recording can no longer resolve a span. This is a limit
of the comparison, independent of the player's technique.
