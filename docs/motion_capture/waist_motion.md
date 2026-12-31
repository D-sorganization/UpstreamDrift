# Waist Motion From Address

A rotating body can carry two points in opposite directions. This report shows
how the observed midpoints of two different waist-marker pairs move during
one swing. Compare their paths before attributing a change to the pelvis.

## Make a Report

From the repository root, generate a standalone report with the bundled driver.

```bash
python3 -m src.shared.python.motion_matching.waist_report data/C3D_TA_Driver.c3d waist.html --label "Driver"
```

Use an unused output filename. Open the resulting HTML locally in a modern
browser with JavaScript enabled. The report embeds its viewer and CSV. It
does not require a server or contact an outside service.

The command accepts a canonical C3D via the existing capture contract or a
Y-up TRC in metres or millimetres with the same marker names. For multiple
recordings supply display names and validated captures from Python.

```python
from pathlib import Path

from src.shared.python.motion_matching.tour_capture_contract import load_tour_capture
from src.shared.python.motion_matching.waist_motion import capture_waist_motion
from src.shared.python.motion_matching.waist_report import waist_html

recordings = {
    club: capture_waist_motion(load_tour_capture(Path(f"data/C3D_TA_{club}.c3d")))
    for club in ("Driver", "Iron")
}
page = waist_html(recordings, note="One example per club. Compare like clubs for coaching.")
with Path("paths.html").open("x", encoding="utf-8") as stream:
    stream.write(page)
```

Only include material suitable for the recipient. The report embeds every
trial, both paths, the labels and the note even when one selection is visible.

## Read the Movement

- Start at the top. A triangle marks the top and a square marks estimated
  impact. The circle and diamond follow the current recorded sample. A dashed
  line shows the backswing. A solid line shows the downswing.
- Try **Side pair** and **Rear pair** separately. **All trials** holds the
  millimetre scale fixed across every recording. **This trial** fits the
  selected recording. Both preserve the same scale on all three axes when
  changing phase or hiding a marker pair.
- Select a phase, use the slider or step by sample. Tap near a trace to jump
  to the nearest visible point in that projection. At crossings, use the
  frame number and step buttons to distinguish overlapping samples.
- Playback uses the original timestamps and pauses for manual changes. A
  jump to an event outside the selected phase restores the full path.
- Print to keep the current recording, frame and views. **Download both
  paths** exports the selected trial from address through estimated impact,
  including original zero-based frame indices and sample times in seconds.

## Coordinate and Marker Definitions

Event detection uses the native Z-up world from the turn receipt. The report
requires clubhead support at the three estimated events. The detector may
fill missing tracking observations to locate events. The waist positions
themselves remain unfilled. For externally reviewed events, call
`waist_motion` with a `CaptureTurnInputs` in Z-up metres on the same clock.

At address the horizontal direction from LAnkleOut to RAnkleOut defines
positive right. The perpendicular toward the toes defines positive forward.
Both LToeIn and RToeIn must be in front of their ankles and HeadTop must
be above the ankles. Vertical is positive up. Stance width is the horizontal
ankle separation and must lie between 0.05 and 2 metres.

**Side** is the midpoint of WaistLeft and WaistRight. **Rear** is the midpoint
of WaistLBack and WaistRBack. Each displacement starts at its own address
position. Positive and negative directions refer to this fixed stance throughout
the swing. A missing address disables the corresponding path. Missing samples
produce gaps and empty CSV fields. Lines also break across timestamp jumps
longer than 1.5 times the lower median interval.

The ankle line does not establish the target line. These are marker paths.
They cannot determine joint centres, spinal tilt, pressure, load transfer or
whether a movement needs correction. Impact is a kinematic estimate.
