# Check Club Rotation Timing Across Sampling Rates

Choose the same kind of event in each swing. Compare how long before that
event the club completed half its angular travel in a short window.
A positive difference means the halfway point came later in swing B.

## Create a Report

Use two local JSON files accepted by
`src.shared.python.biomechanics.golf_trajectory.golf_trajectory_from_dict`.
Each needs one swing, timestamps in seconds and a measured club segment.
Set `club` to the exact segment key if it differs from `club`. The segment
includes positions in metres and proper local-to-world rotation matrices.
Represent a missing orientation with a matrix of nine nulls. A missing
position alone does not invalidate a measured orientation.

For example, given two such files with selected frames 481 and 485, run

```bash
python -m src.shared.python.biomechanics.rotation_sampling_report \
  --reference driver.json --reference-frame 481 \
  --swing iron.json --swing-frame 485 \
  --keep-every 3 --lead-ms 75 --output comparison.html
```

Frame indices start at zero. Select interior frames with observed club
orientations. Choose a new output name. Open the HTML locally, expand
**Inspect Individual Offsets** for the detailed table and print the
desired view. Use a new `.csv` name to export each retained grid instead.
The output omits paths, raw poses, source names and subject metadata.
Keep the numerical results with the session's confidential records.

## Choose a Clock

- **Common rate.** Use `--hz 120` when both native rates divide evenly by
  120 Hz. This is the default. For 360 and 240 Hz, there are three possible
  starting offsets for A and two for B. Six pairs result.
- **Common stride.** Use `--keep-every 3` for one retained pose in three.
  A 360 Hz driver yields 120 Hz. A 359 Hz iron yields 119.667 Hz. The
  elapsed times remain on the two measured clocks. No frame is invented.

The recording must have uniform spacing within 0.1 ns of an integer-Hz
period. Only the uninterrupted run around each chosen frame is used.
Offset zero retains the chosen pose. Other offsets advance the grid by
that many native samples. Sampling a gap on either side cannot conceal it.

## Calculation and Limits

For retained orientations $R_i$, the world angular velocity on an
interval is the rotation vector of $R_{i+1}R_i^T$ divided by elapsed
seconds. The shared `angular_velocity` routine averages adjacent vectors
at interior poses and uses one-sided estimates at the ends. It withholds
ambiguous half turns. Rotation must be resolved below half a turn per
retained step. Verify the mounting, conventions and filtering independently.

**Hold Frame Time** uses the original anchor time, including when that
instant falls between retained observations. **Find Peak Again** uses
the greatest observed angular speed within 50 ms of the selected frame.
For numerical ties choose the closest frame, then the earlier one.
An endpoint peak, zero speed or missing coverage can prevent a reading.
A maximum on the search boundary may hide a larger value beyond it.

Interpolate speed linearly over the selected lead interval ending at the
anchor. Integrate each trapezoid and solve for the first time the
cumulative integral reaches half the total. A zero total or incomplete
window is unavailable. The CSV times are in milliseconds relative to
each corresponding anchor. Peak shift is relative to the original frame.
Each range runs from the minimum B minus maximum A to the maximum B minus
minimum A, using complete pairs only.

The method drops frames without an anti-alias filter. It evaluates
sensitivity to missing samples. It cannot establish ball contact, compare
sensor accuracy, recover unobserved turns or define a professional norm.
Treat changes smaller than one sample cautiously. Avoid coaching a
direction that changes with the selected clock.

## Verification

Run `python -m pytest tests/unit/biomechanics/test_rotation_sampling*.py`.
The analytic check uses angular speed proportional to time since a
known origin and inverts its squared-time integral at a boundary between
samples. Other cases exercise omitted poses, incompatible rates, zero
travel, file safety and signed differences.
