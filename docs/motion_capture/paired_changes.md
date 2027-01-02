# Compare Paired Changes in a Session

Use this view to ask how consistently a recorded measurement changes between
two checkpoints. Start with a single reference and several trials from one
player. Keep clubs, handedness, calibration and marker definitions comparable.
A selected example does not establish a professional range.

1. In **Compare Two Swings**, open a GolfMetrics JSON as **Reference Clip**.
   The reference needs a scalar channel and two distinct event samples.
2. Choose **Compare Paired Changes** and select the session files together.
   The separate **Player Clip** is excluded. Each new selection replaces
   the session, even if a file fails validation. Closing this tool or loading
   a new reference clears the session.
3. Select a measurement and two events. The list follows sample order in the
   reference. Check the source and calibration of each trial under **Check
   Recordings and Exclusions**. Confirm the comparison only after reviewing
   both events, units and angle conventions.
4. Use **Inspect Swing** to follow the solid line with circles. The dashed
   line with diamonds is the reference. Each grey line belongs to one
   other trial. Lines can overlap. Check the sample indices and elapsed
   time below the plot before discussing tempo. The connecting line shows
   two observations and says nothing about the motion in between.

## Check the Arithmetic

For each file, subtract its start reading from its end reading. For three
trials with readings 10 → 80, 100 → 101 and 120 → 90 degrees, the changes
are +70, +1 and −30 degrees. The median change is +1 degree. Subtracting separate endpoint medians gives
−10 degrees instead. The middle half runs from −14.5 to +35.5 degrees by linear interpolation at ranks
0.25 and 0.75 times the number of intervals in the sorted list. The
reference contributes no weight. Fewer than three complete pairs yield
individual readings only.

Missing, reversed or simultaneous events, missing readings and incompatible
channel definitions are excluded by trial. A gap between endpoints does
not alter a measured pair. Angular changes over half a turn are excluded.
Smaller changes may also cross a wrap boundary. Use only unwrapped linear
measurements with matching conventions. A larger change carries no score.

Keep up to 60 session files under 32 MiB combined, at most 16 MiB each.
The reader rejects repeated recordings even under a new filename.
File names remain visible locally. Close the view before screen sharing.

## Check Endpoint Timing

Choose **Check Endpoint Timing** after inspecting the paired changes.
Start at ±1 sample. For each trial, move the start and end independently
to the preceding, recorded or following sample. That makes nine possible
changes for one trial. Repeat the check for the reference on its own clock.
The chart shows the extreme measured changes and the original reading.
Its shared axis stays fixed when you select another swing.

- **Above** means even the smallest trial change exceeds the largest
  reference change at the five significant digits shown. **Below** means
  even the largest falls short of the smallest reference change.
- **Overlap** includes ranges touching at the displayed precision.
  Separate observations can still differ within the ranges.
- **Incomplete** means a needed pair is unavailable. For example, a single
  missing start reading can remove three of nine combinations. A missing
  original pair prevents the entire check for that recording. The reader
  stops at clip boundaries and adjacent sample intervals longer than
  three times the median interval. Earlier and simultaneous end samples
  are excluded. A partial bar cannot establish a direction.

Select any swing row to inspect its elapsed clock offsets and change
the selection in the original chart. Clock offsets describe reachable
timestamps, including any with missing measurements. Check ±2 or ±3 samples
to widen the search to 25 or 49 combinations per recording. The original
session median stays fixed.

At 240 Hz, one step is about 4.17 ms. At 360 Hz it is about 2.78 ms.
The sample count is shared while the elapsed time can differ. Choose the
range to reflect the event marking process. These are possible shifts
around two chosen samples. They assign no likelihood to a shift and
cannot quantify marker placement error or anatomical accuracy.

## Prepare a Session Handout

Open **Check Endpoint Timing** and select a trial. Set the sample shift
before choosing **Prepare Session Handout**. Add a cue of up to 180
characters. A short question such as “Where did the wrist change
direction?” gives the player a specific observation to check on replay.

- Leave **Include All Swings** off to show the example and one trial.
  Session statistics and the shared plot scale still describe the whole
  session. Turn it on to include every trial, including exclusions.
- Choose **Preview Handout**. Read the measurement name, event labels,
  unit and cue for any identifying details. The file omits capture
  sources, filenames, calibration IDs and the underlying time series.
  The selected readings themselves can be sensitive.
- Choose **Save Handout** and open the HTML in a browser. It contains
  its own print styles and requires no script or internet connection.
  Use the browser print dialog for a paper copy or PDF. Disable browser
  headers and footers to keep local paths off printed pages.

Changing the scope, cue, trial or shift requires another preview. Closing
the handout editor discards the cue. Closing the entire session also
clears the imported files.
