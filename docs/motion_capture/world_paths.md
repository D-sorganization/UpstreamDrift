# Compare Event-Relative Swing Paths

Open **Analysis Tools → Biomechanics and Convention Plots → Compare Two
Swings**. Load [two local GolfMetrics exports](trace_review.md). Choose
**Compare Paths** when both have compatible world positions. Try a
clubhead point with **impact** or a segment origin with **top**. Confirm
that the event, club, point definitions, handedness, calibration and axis
directions make sense together. The software cannot establish these from
matching channel names.

## Read the Display

- A wide line and circle identify reference A. A narrow line and diamond
  identify player B. The ring marks each point's position at the selected
  event. Choose XY, XZ or ZY. The first coordinate points right and the
  second points up. The plot keeps both axes and clips at one scale
  throughout playback. The readings below show all three components
  and their Euclidean length in metres.
- **Start** moves to the earliest retained time, **Event** returns to
  zero and **Play** runs once through the window. Play again at the end
  to restart. The rate ranges from 0.05× to 1×. Slow playback can make
  brief changes easier to inspect. A busy screen can skip observations.
- Step through one original clock with **Previous A** or **Next A**, or
  use the slider's left and right arrow keys. The B buttons step through
  the other recording. Check both zero-based sample numbers and actual
  times. Neither clock is resampled. Close or Escape ends the review.
- **Maximum gap** limits the time a symbol can hold its last reading and
  the interval a stroke may join. For 240 Hz and 360 Hz recordings,
  start at 5 ms. A partial XYZ row breaks a stroke even at a generous
  limit. **Recent samples** adds fading dots for up to 48 measured
  positions since the last break. Dot density depends on sample rate.

## Check the Calculation

The [GolfMetrics writer](../../src/shared/python/biomechanics/golf_trajectory.py)
stores seconds, zero-based event indices and values grouped by channel.
Only three-component world channels in metres with identical keys and
definitions, world frames and conventions are eligible. A null component
makes that row unavailable. Inspect the definition to ensure the triple
represents a position. Segment-local and angular velocity channels do
not qualify. A missing event position blocks that selection.

For each clip independently subtract the selected event's XYZ position
from every retained position. Subtract its timestamp and round the
offset once to the nearest nanosecond. Reject ambiguous clocks. Within
the inclusive window, display the latest sample at or before the cursor
until the gap limit or the final sample. Evaluate that limit at the same
resolution. Comparing decimal milliseconds directly previously broke a
12 ms connection between 4.1 and 16.1 ms due to floating-point rounding.

The plot radius in metres is the largest absolute projected coordinate
across both clips and the whole window. Use 0.01 m for a stationary
projection. The view translates the origins without rotating, mirroring
or scaling either swing independently. Connecting strokes aid reading.
They do not supply measured intermediate positions. The displacement
from an event is a straight offset, distinct from distance travelled
along a path. There is no body fitting or inference of target direction.

## Reproduce a Check

In `ui` run `npm run test:run -- traceReview`. The synthetic pair has
different clocks and unequal world origins. Both readings must be zero
at the event. One step forward on A reaches +10 ms. A has a missing
coordinate and B shows its +7 ms sample. Set **Maximum gap** to 2 ms
to hide that three-millisecond-old reading. Select the event named
**gap** to verify the missing-origin warning.
