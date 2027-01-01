# Check a Personal Range at a Swing Event

Open **Analysis Tools → Biomechanics and Convention Plots → Compare Two
Swings**. Choose a local [GolfMetrics export](trace_review.md) under
**Player Clip**. Expand **Personal Event Range**. The range reads only
the player clip. You can still load a reference to use the comparison
alongside it.

## Test an Event Mark

1. Select a scalar measurement and an event. Check the definition, units,
   coordinate frame, convention, side, calibration and event mark. Use a
   quantity on a linear scale. Exclude wrapped angles and categories.
2. Agree on a question with the player and set lower and upper limits.
   These are inclusive. The application supplies no recommended limits.
   Add a short cue if useful. Avoid names and other identifying details.
3. Select one, two or three recorded samples on each side and choose
   **Check Range**. Read the diamond first. Check the original sample
   index and elapsed time on each side. The dots share a horizontal
   measurement scale across rows. Rows follow sample order even
   on an irregular clock.
4. Try one additional sample each way. If the conclusion changes, show
   the individual readings. Verify the event in the source recording.
   Use **Full Precision** to inspect the numeric values held by the
   browser. Display precision does not establish sensor accuracy.

For example, consider five readings of 9, 10, 11, 12 and 13 in the same
unit, with the event at 11 and personal limits of 10 and 12. Checking
one sample either side gives **All inside**. Checking two gives
**Varies by sample**. Missing values and requests beyond either end of
the recording give **Incomplete window**. The individual readings that
remain available still appear. The check cannot determine what occurred
between samples or estimate the probability of a particular outcome.

## Reuse a Plan

After a check, **Save Plan** downloads a local JSON file. It contains
the event and channel keys, measurement definition and frame, unit,
world frame, convention, limits, sample count and cue. Check those
fields for sensitive text. The file excludes the source field,
calibration ID, filenames, timestamps and measurements.

Select another player clip. Choose **Load Plan** to replace the settings,
then review them before checking again. Plans use the
`upstreamdrift/personal-range/1` format and have a 32 KiB limit.
An unknown field, a different measurement definition or a missing event
prevents reuse. Matching metadata alone cannot establish that a different
recording used the same calibration, club, player or event marking method.
The same number of adjacent samples can cover a different time interval.
