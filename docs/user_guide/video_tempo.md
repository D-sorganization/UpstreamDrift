# Compare Swing Tempo in Video Analyzer

## Mark the Clip

1. Choose a local video and open **Compare tempo**. Pause just before
   takeaway. Enter the frame rate of the file you are watching.
2. Select **Mark address**. Repeat at the reversal of the club at the top and
   the visible frame nearest ball contact. Select a recorded time to revisit
   it. Use the step buttons to move by one nominal file frame and mark again.
   A browser seek can land between captured frames. An edited file can repeat
   or omit frames.
3. Choose the club and confirm real time or constant slow motion. Leave the
   timing unknown for speed ramps. Use the same event definitions for your
   reference. Times in milliseconds use the video clock, so slow playback
   stretches the displayed times.
4. To reuse the marks, open **Export labels**. Use a short alias for the
   player and a unique label for the original source video. **Export marks**
   saves one observation in seconds and the nominal step. It excludes the
   video and any loaded comparison. Marks and settings stay while the clip is
   loaded, even if you close the controls drawer. Changing the video clears
   the study.

## Read the Split

The ratio divides elapsed time from address to top by elapsed time from top
to contact. The bars show both periods as fractions of the total. Slowing the
entire swing by a constant factor preserves the ratio. Moving the top mark
later increases the backswing and shortens the downswing at the same time.

Try moving just the top mark by one step. The sensitivity range also allows
the other two marks to move independently by one step. The lower limit uses
a later address, earlier top and later contact. The upper limit uses the
opposite shifts. The current clip is bounded by zero and its duration.
Imported rows provide no end time, so only the zero bound applies. When
neighboring windows touch or overlap, the display keeps the original ratio
and withholds the range and direction. The ranges describe the chosen shifts.
They do not measure statistical confidence or the accuracy of a camera.

## Bring a Timing Library

Select **Load timing library** and choose a local JSON file up to 2 MB.
Here is a synthetic example using frame numbers.

```json
{
  "schema": "tempo-library/1",
  "title": "Practice round",
  "rows": [
    {
      "player": "A",
      "source": "A1",
      "club": "driver",
      "mode": "real-time",
      "address": 12,
      "top": 102,
      "contact": 132,
      "step": 1
    }
  ]
}
```

With these marks the ratio is 3.00 and the top occurs at 75% of the interval.
Combine the rows of your own exports into one array. Use one clock per row.
Keep each player's alias consistent across recordings and reuse the same
source label for views from the same file. Labels are case sensitive.
Include only observations you have permission to use.

The importer checks the exact fields and 1 to 10,000 rows. Use nonempty
labels and a title of up to 100 characters each. Times must be finite,
nonnegative and strictly increasing. The step must be positive. Club choices
are `driver`, `iron`, `fairway`, `hybrid` and `wedge`. Playback modes are
`real-time` and `uniform-slow`. An invalid row rejects the whole file.

## Interpret a Reference

Only matching club and playback groups contribute. The study takes a median
within each player's source video, then across videos for that player, then
across players. The same reductions apply separately to each range endpoint.
A missing range in any matched observation withholds the group range.
Multiple views can still represent the same swing. Review duplicates before
interpreting counts.

The histogram places each player's median ratio on the time-to-top scale.
Each bin spans 2.5 percentage points. The horizontal axis zooms to fit the
clip and group. With at least four players the shading shows the middle half
of the player ratios, using linear interpolation at 25% and 75% of the
ordered index span. The group describes only the selected recordings.
A difference alone cannot establish skill or a target tempo.

For background on event definitions and frame annotation, see
[McNally et al., GolfDB, 2019](https://arxiv.org/abs/1903.06528).
