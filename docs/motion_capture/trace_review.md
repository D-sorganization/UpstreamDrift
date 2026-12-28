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
  the nearest readings may be several milliseconds apart. B − A uses
  the original measurements. Missing values break the line and suppress
  the difference. The viewer never extends the first or last sample.
- Every channel needs a value per timestamp. Include explicit nulls for
  missing scalar observations. The viewer cannot identify an omitted row
  from timestamps alone. It accepts 2–100,000 increasing times in seconds.
  Event indices start at zero.

## Threshold Span Bands

How far before and after a marked sample did consecutive recorded samples stay at or
above a fraction of that sample's own reading? A rolling mean answers a different question,
and the highest sample alone cannot show how narrow a peak was. `measure_threshold_spans`
answers it per recording; the Compare Two Swings panel surfacing it is a follow-up.

Each band is `fraction * marked reading` for a fraction in (0, 1], so bands of the same
fraction share one scale even when the two swings differ in amplitude or sample rate. The
marked sample is a reference, never an assumed peak, so a taller neighbour stays inside. A
walk that hits a missing value, an excessive interval, the selected window or the record's
end is **unresolved**, so its width is a lower bound, and a lone qualifying sample carries
no duration. Nothing is interpolated or graded.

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
