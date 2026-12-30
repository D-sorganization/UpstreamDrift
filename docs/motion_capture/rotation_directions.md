# Rotation Directions

Two segments can rotate at the same speed and still move differently. For
example, two angular velocities of 300°/s give a zero speed gap. Perpendicular
directions yield a relative angular speed of about 424°/s. Opposite directions
give 600°/s. This view lets a coach see where that distinction matters.

## Build a Local Report

Supply calibrated `GolfTrajectory` recordings with distinct source labels, a
consistent segment map and an independently selected event index for each.
The first recording controls playback. All indices are zero-based.

```python
from pathlib import Path

from src.shared.python.biomechanics.direction_report import direction_html

html = direction_html(
    [(reference, reference_pin), (observed, observed_pin)],
    {"Body": ("Pelvis", "Back"), "Delivery": ("Back", "Club")},
    event="First video frame with visible ball motion",
    max_step_ms=6,
    window_ms=(-250, 100),
    note="Video pins are approximate. Back is an upper-body proxy.",
)
Path("directions.html").write_text(html, encoding="utf-8")
```

Open locally. Select a pair and comparison or choose the reference itself
for a single view. Scrub the trace, step with the slider arrow keys or play
in slow motion. Event returns to the chosen instant. Fit both traces to see
smaller changes or use the full 180° range for consistent vertical scaling.
Print freezes the current view. Review the source, calibration, world frame,
event and notes before sharing. The file embeds these labels and the derived
measurements for **all** included trials.

## Interpret the Arrows

The shared `golf_trajectory.angular_velocity` routine computes spatial rates
from local-to-world orientations. Let **a** and **b** be simultaneous angular
velocities in degrees per second in the same world frame within a recording.

- **Speed gap** is the absolute difference in their lengths.
- **Relative speed** is the length of **b − a**, drawn between the arrow tips.
- **Direction angle** uses atan2 of the cross product length and dot product
  of their unit vectors. It ranges from 0° to 180°.

Each card places both vectors in their common plane. The diagrams share one
scale at each instant and rescale together during playback. Screen directions
are schematic. Use the trace to compare values across time.

## Check the Evidence

Require both poses at three successive observations, with each adjacent step
within the specified budget. Choose a budget above expected jitter and below
a missed frame where possible. The example fits stable 240 Hz and 360 Hz
clocks. The comparison uses the nearest sample within half that budget and
shows its actual offset. Gaps stay visible. The source must resolve rotations
below half a turn per step. Aliasing can remain undetectable.

Angles become unstable near rest. The default 30°/s display floor is adjustable
and has no clinical meaning. The speed values remain available. Check the
sensitivity to event selection, sampling rate, filtering, segment definitions
and sensor movement before comparing swings. A constant local frame change
cancels in the spatial rates. Sensor slip can still change the result.

Studies of [continuous pelvis and thorax motion](https://pubmed.ncbi.nlm.nih.gov/20185139/)
and [coordination by vector coding](https://pubmed.ncbi.nlm.nih.gov/28287933/)
motivate examining the full trace. This report measures an instantaneous 3D
angle between angular velocities. It provides no vector-coding coupling angle,
posture estimate, energy transfer, skill classification or normative range.
