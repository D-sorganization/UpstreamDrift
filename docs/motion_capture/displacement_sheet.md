# Print a Swing Displacement Sheet

Compare two compatible `GolfMetrics` measurements. A can be the
player's baseline or a reference recording. Choose points and names
that a coach can verify. Check the equipment, point definitions,
calibration, handedness and event method before interpreting a comparison.

## Try a Known Example

Run from the repository root with NumPy and SciPy installed.
This synthetic test uses two straight tracks to make the answer easy
to check. It writes an HTML file to a new directory.

```python
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from src.shared.python.biomechanics.displacement import Window
from src.shared.python.biomechanics.displacement_sheet import displacement_sheet
from src.shared.python.biomechanics.golf_trajectory import GolfMetrics, MetricChannel


def example(step_m):
    times = np.arange(9, dtype=float) * 0.025
    positions = np.zeros((9, 3))
    positions[:, 0] = np.arange(9) * step_m
    point = MetricChannel(positions, "m", "Test point", frame="world")
    return GolfMetrics(
        times=times, channels={"point": point}, events={"impact": 6},
        source="Synthetic", world_frame="Z up", summaries={}, unavailable={},
    )


sheet = displacement_sheet(
    example(0.001), example(0.004),
    Window("impact", before_ms=100, radius=1, tolerance_ms=3),
    {"point": "Test position"},
    labels=("Baseline", "Repeat"),
    cue="Try a second event mark and check whether the ranges overlap.",
)
path = Path(mkdtemp()) / "displacement.html"
path.write_text(sheet, encoding="utf-8")
print(path)
```

Open the file locally and choose **Print**. Expect 4.0 mm over
100 ms for A and 16.0 mm for B. A spans 2.0–6.0 mm and B spans
8.0–24.0 mm. The times span 50–150 ms. The wider range is a consequence
of shifting the two endpoints independently.

For real measurements, pass the results of
[`compute_golf_metrics`](../../src/shared/python/biomechanics/golf_trajectory.py).
Choose one to six shared channels such as `clubhead_position` or
`segment.pelvis.position` when present. The keys select the data. The
values supply the names printed on the page. The event name, labels
and practice cue appear in the output. Leave identifying details out
of those fields. The report does not include source files, calibration
identifiers or raw trajectories.

## Check the Timing

Each clip uses seconds on its own increasing clock and a zero-based
event index. Convert event-relative times and the requested lookback
to the nearest nanosecond. Reject collapsed ticks. Select the recorded
sample before the event closest to the requested time, preferring
the earlier sample on a tie. Never extrapolate. The tolerance in
milliseconds applies to that nominal selection. Read its actual duration
on the page. Times normally display to two decimal places. Printing
every fractional digit made high-rate recordings difficult to read.

For each world point in metres, report 1000 times the three-dimensional
Euclidean distance between endpoints. Shift each endpoint independently
by every integer from −r to +r samples for r from 1 to 3. Each clip
has (2r + 1)² possible intervals. The extremes of their displacements
cover all (2r + 1)⁴ pairings between recordings. The verdict requires
strict separation after rounding the limits to 0.1 mm.

Missing endpoint coordinates, overlapping endpoint windows or shifts
outside the clip prevent a complete range. A supported nominal reading
remains visible. Interior gaps cannot affect the two endpoints. This
measurement gives no path length, peak speed, direction, probability
or assessment of skill. Reproduce the calculation and rendering checks
with `python -m pytest tests/unit/biomechanics/test_displacement.py`.
