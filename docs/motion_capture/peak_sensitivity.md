# Inspect Peak Timing Across Smoothing Windows

A narrow spike can become the largest reading in one trace. After averaging,
a broader movement earlier in the swing may become the maximum instead.
Before explaining a sequence, inspect the traces and check whether the same
peak remains dominant at several reasonable settings.

## Create a Figure and a Table

Use a `GolfMetrics` recording containing the selected channels and an explicit
sample index for the event. This example assumes pelvis, thorax and club
angular velocities in rad/s and a verified impact sample.

```python
from pathlib import Path

from src.shared.python.biomechanics.peak_sensitivity import peak_sensitivity
from src.shared.python.biomechanics.peak_sensitivity_plot import plot_peak_sensitivity

study = peak_sensitivity(
    metrics,
    [
        "segment.pelvis.angular_velocity_world",
        "segment.thorax.angular_velocity_world",
        "segment.club.angular_velocity_world",
    ],
    event="impact",
    window_ms=(-350, 150),
    smoothing_ms=(25, 50),
)
figure = plot_peak_sensitivity(
    study,
    title="Driver speed profiles",
    note="Same setup and event across all settings. Inspect the two largest peaks.",
)
figure.savefig("speed.pdf")
figure.savefig("speed.png", dpi=180)
Path("peaks.csv").write_text(study.to_csv(), encoding="utf-8")
```

The array of window durations is adjustable. Raw speed is always included.
For legibility the figure accepts up to three averaging durations. The data
API accepts more. The result retains channel definitions and coordinate
frames. Include these details with exports and review labels before sharing.

## Read the Figure

- **Time of maximum** shows offsets in milliseconds. Each marker shape
  identifies one processing choice. The vertical offset between shapes
  separates overlapping marks. Negative times precede the selected event.
- **Speed profiles** show magnitudes, with an independent vertical scale
  for each channel. Compare the labeled values when comparing amplitudes.
  A hollow marker means the maximum touches a search boundary or gap.
- **Tie** means two or more equal positive maxima within a relative
  tolerance of 1e-10. The plot marks all of them in the speed profile
  and omits the ambiguous marker from the timing summary.
- **Edge** flags a maximum without observations on both sides inside its
  supported interval. Extend the recording or the search window if possible.
- **Missing peaks** include a stationary signal and an interval without
  any supported estimates. Check the `support` column in the CSV to tell
  those cases apart.

The table includes an ordinal and channel key, speed unit, full averaging
width, maximum speed, first and last times sharing the maximum, count of
such samples, number of supported samples and the edge flag. Unavailable
measurements stay blank. Raw speed uses width zero.

## Measurement Contract

Use a common unit of m/s or rad/s. Each input must be a scalar or a vector
of three components with one sample per timestamp. The analysis takes the
absolute scalar value or vector norm **before** averaging. This discards
direction. An axial turn rate and a three-dimensional rotation magnitude
describe different motions even when they have the same unit.

A centered window covers half the stated duration on either side of an
observed timestamp. Its time average integrates the piecewise linear
speed between observations, including partial end intervals. This gives
less weight to densely spaced samples. Missing values and clock intervals
over 1.5 times the median sample period split each signal into separate
runs. Only complete windows within one run contribute.

The search interval limits candidate timestamps. The average may use
samples outside that interval if the same run continues. All traces use
the original event as zero. For example, anchoring to raw maximum club
rotation does not force the smoothed club maximum to occur at zero.
That event also cannot establish ball contact.

Changing an averaging duration is a sensitivity check. It cannot correct
sensor drift, recover missing measurements, determine a confidence
interval or establish a professional sequence. Check the camera or sensor
setup and upstream filtering before comparing sessions.
