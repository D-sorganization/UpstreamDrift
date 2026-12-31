# Orientation Replay

Use this view to ask how different a segment's orientation is from its orientation at a selected instant. For example, choose the upper body relative to the pelvis, pin the transition, and compare two downswing curves on the same clock. Repeat with the upper body in world coordinates to see the effect of removing pelvis motion.

## Generate a Comparison

Use existing `GolfTrajectory` records with local-to-world segment rotations. Pass each recording with the zero-based sample index of the same identified event. Use unique display names in `source`. The report includes those names, world-frame and calibration labels, notes and all curves. Review the file before sharing.

```python
from pathlib import Path

from src.shared.python.biomechanics.orientation_replay import OrientationView
from src.shared.python.biomechanics.orientation_report import orientation_html


def compare_turns(first, second, first_transition, second_transition):
    html = orientation_html(
        [(first, first_transition), (second, second_transition)],
        {
            "Trunk relative to pelvis": OrientationView("thorax", "pelvis"),
            "Trunk in world frame": OrientationView("thorax"),
            "Pelvis": OrientationView("pelvis"),
        },
        event="Transition",
        anchors_ms=(0, 50, 100),
        window_ms=(-100, 300),
        note="Check that both swings use the same transition definition.",
    )
    Path("turns.html").write_text(html, encoding="utf-8")
```

Use the actual segment names in the supplied trajectories. An absent segment disables only the affected view. If the event is a speed peak, label it as such. Ball contact needs independent evidence.

## Read the Replay

- Time zero stays at the declared event. **Measure from** changes the comparison pose without shifting either recording. The dashed vertical rule marks the requested time. Each readout names the actual pin and sample time.
- The solid line uses the outer arc and the dashed line uses the inner arc. Read the degree labels when comparing arcs of different radii. Select **Single swing** to isolate the first trial.
- Scrub the chart or use the arrow keys on the slider to step through the first recording. Home and End select the window limits. Slow playback moves a common time cursor. Displayed measurements always come from native samples.
- **Fit chart** selects one shared scale based on both visible traces. The arcs always span 0–180°. Check the axis before comparing screenshots.
- **Export CSV** saves selected recordings in long form. A row with a missing orientation carries a status and a blank angle. The export retains unrounded values. **Print** takes the current selection and cursor into a landscape sheet.

## Geometry and Limits

Let R be the segment's local-to-world matrix. For a moving base B, first form Q = BᵀR at every sample. Otherwise use Q = R. The value is the principal rotation angle of Q(t)Q(pin)ᵀ. Fixed changes of laboratory axes or constant local mounting rotations leave that angle unchanged. A sensor slipping on the body, a flexible marker group or a different physical attachment site can still affect it.

The shortest angle has no sign and cannot exceed 180°. A 200° turn from the start can read 160°. It cannot establish spin direction, accumulated angular travel or rotation about an anatomical axis. Each comparison measures a change within one recording. It does not measure the angular distance between two golfers.

Pins use the nearest timestamp within half the median interval of that recording. Ties go to the earlier timestamp. A missing frame at the selected time disables its curve. Gaps exceeding 1.5 times the median interval break plotted lines. The report does not extrapolate past the available samples. A missing anchor cannot be replaced by a convenient nearby pose.
