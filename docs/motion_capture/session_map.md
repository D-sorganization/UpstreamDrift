# Inspect Individual Swings on a Session Map

Open **Analysis Tools → Biomechanics and Convention Plots → Session Map**.
Choose a separate reference and up to 30 attempts in the [GolfMetrics
format](trace_review.md). Each file can be up to 16 MiB. The attempts
together can be up to 32 MiB. They stay in memory in the browser.
Closing Session Map discards this selection.

## Compare Attempts

Use a scalar on a linear scale. Avoid wrapped angles. Choose a measurement
and an event from the reference. The source list identifies each recording
by its order in the file selection. The comparison checks the world frame,
convention, measurement definition, measurement frame and unit. Incompatible
rows stay visible with a reason. Replacing any file clears the comparison.

Review the club, side, calibration, event definition and independence of the
attempts. The software cannot establish that two files record different swings
or that a reference belongs to a professional. One example cannot set a
population standard. Confirm the review again after changing measurement
or event.

## Inspect the Timing

Column zero is the selected event in each recording. The other columns
use elapsed milliseconds from that event. Choose a spacing of 20, 50 or
100 ms. Choose a tolerance of zero, two or five milliseconds.

- The nearest recorded sample wins, with the earlier one winning ties.
  Offsets are rounded to the nearest nanosecond before lookup.
- Each sample must be within tolerance of the target and of the other
  sample. For example, samples at 16 and 24 ms are both within five
  milliseconds of 20 ms. They are eight milliseconds apart, so the map
  withholds the difference.
- Missing values, incompatible channels and times outside either recording
  never contribute. The map does not interpolate or bridge missing values.

## Read the Colors and Signs

Tap a cell or use arrow keys. Home and End select the ends of a row.
Read the paired count, measurement values and actual times above the table.
Open **Stored Values** to inspect full numeric precision. On small screens,
a strip shows the selected row in full. Scroll to reach more columns.

A blue minus means the attempt is lower. An orange plus means it is higher.
An equals sign means zero difference. A cross means unavailable. Color
intensity scales with the largest supported absolute difference on this
map. It can change after a setting or file change. Read the numeric
difference when comparing separate maps. Neither sign indicates quality.
