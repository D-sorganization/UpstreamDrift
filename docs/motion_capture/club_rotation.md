# Compare rotation at both ends of the club

In a coaching review, a change in the total rate can be easy to see and hard
to explain. Use this study to find **which component changed** and **whether
both ends changed together**. It runs locally and uses the source clock.

## Open a trial

From the repository root, install the C3D reader dependencies used by motion
matching and run the following command with a new output path.

```bash
python -m src.shared.python.motion_matching.club_rotation_report \
  data/C3D_TA_Driver.c3d driver-rotation.html --sample 475 --title "Driver delivery"
```

Open the resulting HTML locally. The report embeds only a title, timestamps,
derived rates and display metadata. It includes no file path or raw markers.
The rates can still be sensitive. Share a report only with permission.

1. Select **40 ms**, pin sample 475, then press **+1** twice. The two dashed
   and solid vertical lines mark the pin and the current observation. Sample
   numbers start at zero. Elapsed time comes from timestamps, including on
   nonuniform clocks.
2. At sample 477, inspect **Across** for the head and grip. On the example
   driver the values are about 14.76 and 38.91 rad/s. Change to degrees per
   second to match the units in another lesson. Both rate diagrams keep the
   same scale while the cursor moves.
3. Select a time on the chart or use the slider arrow keys. A missing
   estimate stays blank in the CSV and appears as a dash on screen. The
   slider includes all original samples, even if the chart is zoomed in.
4. **Return to pin** restores the selected moment. **Export CSV** includes
   the visible window, rate units in column names, source time in seconds
   and time from the pin in milliseconds. **Print view** captures the
   current sample and pin.

The initial sample must have two centered estimates. Without `--sample`,
the report opens at the highest supported head rotation speed with both ends
available. No impact time is inferred. The pin is a time reference. Changing
it leaves the fitted orientations and speeds unchanged.

## Evidence and interpretation

The file reader expects the documented optical cluster labels
`Marker_3:3:1` through `Marker_3:3:3` on the proximal side and
`Marker_2:2:1` through `Marker_2:2:3` at the head. Use a capture with
declared metres or millimetres. The proximal markers may sit partway down the
club. They do not give a hand or wrist measurement.

For array input, call `club_rotation(time_s, grip_m, head_m)` in
`src.shared.python.motion_matching.club_rotation` or pass those same arrays
to `rotation_html` in the report module. Supply two arrays of shape
`(samples, 3, 3)` with three consistently ordered XYZ sites in metres and
NaNs for missing sites. The clock must be finite and strictly increasing.

Each triangle is registered by a proper rotation against its first shared
observation. The existing angular velocity estimator uses the logarithms of
successive world rotations. Sampling must resolve turns below half a turn
per step. This view requires observations on both sides and excludes steps
above 1.5 times the median interval. Missing or degenerate geometry and
ambiguous half turns interrupt a trace. No gap is interpolated.

Let **u** be the current unit vector from proximal centroid to head centroid.
Each row contains the magnitude of world angular velocity **ω**, its signed
projection **ω · u**, and the magnitude **‖u × ω‖**. Positive rotation
follows the right-hand rule. The last two components combine in quadrature.
The transverse magnitude discards direction, so subtracting two displayed
magnitudes does not give the relative rotation vector. A common moving line
differs from a calibrated local shaft axis. The measurements cannot establish
clubface orientation, elastic twist, shaft loading or contact.

See [reference model fitting](reference_model_fitting.md) for the optical
marker convention and [research on grip and clubhead kinematics](https://pubmed.ncbi.nlm.nih.gov/26967490/)
for context on measurements at different points on the club.
