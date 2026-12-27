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
