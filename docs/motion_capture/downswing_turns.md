# Review Downswing Coordination

Open **Motion Capture** and choose **Review downswing turns** in Capture Controls.
Try **Use driver as A** or **Use iron as A** to start without preparing data.
Each Tour Average example is one recording, so it cannot establish a normal range.
Remove A to change examples. Match club and shot intent for comparisons when possible.

## Read the Two Plots

- The left plot places the pelvis on the horizontal axis and the upper body on the
  vertical axis. A degree has the same length on both axes. Move from the open circle
  at the estimated top toward the square at estimated impact. A nearly horizontal
  section means the pelvis changes angle while the upper line changes little.
- The right plot shows upper turn minus pelvis turn. Change **Upper trunk** to
  **Shoulder girdle** to see how movement of the shoulder markers changes the result.
  The upper back and shoulder lines can move differently. The view suppresses B when
  the ordered marker pairs differ.
- Turn is horizontal line rotation relative to each recording's address, positive
  clockwise from above. A right-hander's backswing is positive. A left-hander turns
  the other way, so every angle changes sign. Compare two recordings of the same
  handedness. The JSON does not record it and the view cannot check it.
  Turn is a projected marker measurement. Avoid inferring joint
  loading, injury risk, swing quality or a prescribed sequence from these plots.
- A is solid with a circular cursor. B is dashed with a diamond. **Show samples**
  marks measured pairs. The values below the plots give exact source indices,
  marker pairs and times, including club marker support out of three.

## Compare Clocks

**Elapsed time** starts each recording at its own estimated top. A shorter path
ends early. **Downswing %** stretches each recording to the same visual duration.
At 50% each cursor is halfway in time from its own top to its own estimated impact.
This aligns endpoints only. Use elapsed time when comparing tempo.

Try 0.05× with **Repeat**, or pause and step through either recording. Stepping
moves the shared clock to the selected recording's adjacent source sample.
Each cursor snaps to a nearest original sample. The difference B − A appears
only when both recordings have a pair. Source indices start at zero.

## Prepare a Local Trial

Run from the repository root with the analysis environment active. Use a new output
path each time. Canonical C3D examples require the optional ezc3d dependency.

```bash
python3 -m src.shared.python.motion_matching.turn_replay data/C3D_TA_Driver.c3d driver.json
python3 -m src.shared.python.motion_matching.turn_replay data/C3D_TA_Iron.c3d iron.json
python3 -m src.shared.python.motion_matching.turn_replay session.trc session.json
```

Use the first two commands to regenerate the examples under
`ui/src/components/analysis/coordination/`. C3D input must satisfy the frozen
canonical capture contract. For other supported trials use Y-up TRC in metres or
millimetres following the same coordinate and landmark conventions. Include
address through follow-through, waist, upper back or shoulder pairs, and the
standard clubhead and grip markers. See `swing_comparison.motion` and
`swing_comparison.turn` for names and fallback order.

Select the JSON as A or B. No file upload is needed. Recordings remain sensitive
even when paths and source trajectories are omitted. Keep exported files private.

## Check Data Quality

The `downswing-turns/1` projection uses the shared matched-swing event detector.
Club or grip motion may be filled for event estimation. Review the estimates
against original recordings, especially near club marker loss. At least one
observed clubhead marker is required at each endpoint. Body turns have no gap
filling. Missing pairs and time intervals over 1.5 times the source median cadence
break the lines. A missing endpoint also suppresses its symbol.

The local reader accepts at most 2 MiB and 2 to 8192 samples with strictly
increasing times. **Download A CSV** and **Download B CSV** save original sample
indices, source seconds, milliseconds from top, percentage, pelvis, selected upper
line and separation angles in degrees, and observed clubhead marker count.
Empty angle cells indicate missing observations. Changing playback speed, clock
or sample visibility leaves the exported measurements unchanged.
