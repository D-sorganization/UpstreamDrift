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

## Verification

Run `npm run test:run -- traceReview BiomechanicsExplorer` from `ui`.
Compare an export against itself. Shift only the recording start time.
The difference at the selected event should still be zero.
