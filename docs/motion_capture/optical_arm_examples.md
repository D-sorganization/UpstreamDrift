# Try Two Optical Swings

Open **Analysis Tools → Biomechanics and Convention Plots → Compare Two
Swings**. Choose **Try Driver and Iron** before picking any files.
If a file is already selected, finish reviewing it before choosing
**Clear Clips**. Clearing drops both selections.

## A Two-Minute Exercise

1. Read the right arm marker angle at the original zero. The driver
   (A) is approximately 128.44° and the 7-iron (B) is 135.79°.
2. Under **Align At**, choose **Tour Baseline Impact**. The underlying
   samples stay unchanged. See how moving zero affects the readings.
3. Choose **Left arm angle**. Compare the direction of the difference.
   Try a shorter window, then switch to **Top**.
4. Use **Save Driver Example** and **Save Iron Example** to keep the
   two [comparison files](trace_review.md). Reload either side with
   another recording. The file buttons only save the original examples.

Each trial uses a different club. The comparison illustrates the effect
of alignment. It cannot establish a professional range or explain what
caused a difference.

## Where Zero Comes From

Times are in seconds from each capture start. All indices are zero based.
The matched-swing event detector estimates **Impact** from head speed
near the lowest head position. **Tour Baseline Impact** uses the stored
trajectory speed estimate from Tour Baselines. Neither verifies contact.

| Trial | Rate | Top | Impact | Tour Baseline Impact | Shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Driver | 360 Hz | 397 | 475 | 476 | +2.78 ms |
| 7-iron | 359 Hz | 394 | 478 | 480 | +5.57 ms |

Both arm channels use the unsigned 3D angle from ShoulderBack through
ElbowOut to WristTop on the indicated side. A straight line gives 180°.
Surface marker placement affects the result. An anatomical measurement
would need joint centre or marker offset estimates. Missing or collapsed
marker rays give a null measurement. The angle channels explicitly use
degrees in the exported trace convention.

## Reproduce the Examples

From the repository root with the motion capture dependencies installed,
print either document with the following commands.

```bash
python -m scripts.export_arm_examples driver
python -m scripts.export_arm_examples iron
```

The script uses the hash-verified C3D files under data, retains their
native clocks and exports just the two scalar channels. The UI loads
these small documents on request. No capture service is needed.

## Compare a Local Optical Recording

From the repository root, use the same Python environment as for the
examples. Confirm that the recording uses metres and positive Y up.
The shoulder, elbow and wrist markers must use the same sites and names
as the examples. Check the capture notes. Identical names alone cannot
establish identical placement.

```sh
python -m scripts.motion_capture.export_local_arms trial.c3d player.json --y-up
```

Choose a new output name. In **Compare Two Swings**, load one saved
example in **Reference Clip** and the new file in **Player Clip**. Choose
**Top**, then **Impact**. Step either side of the estimate before drawing
a conclusion. Each chart uses the native sample times.

Automatic detection uses the same estimator as the examples. It requires
the clubhead triplet Marker_2:2:1, Marker_2:2:2 and Marker_2:2:3. All three
must be observed at estimated impact and on every sample within 10 ms
on either side, with at least one sample before and after. The head
centre must move across the adjacent samples. This check limits the
effect of dropouts. The event detector can bridge gaps farther away.
An estimated event does not verify contact.

For a clip without reliable club markers, supply events you have reviewed.
Replace the illustrative indices below with **zero-based** sample indices
from the start of the file, independent of its original frame number.

```sh
python -m scripts.motion_capture.export_local_arms trial.c3d reviewed.json --y-up --event top=140 --event impact=202
```

Use any subset of address, top, impact and finish in strict swing order.
Supplying even one event disables detection. Only the supplied events
are available to align on. The output identifies reviewed or estimated
events and leaves out the example-specific baseline.

- The input requires 2 to 100,000 frames. Automatic detection needs at
  least four. A missing label is an error.
- By default, an arm marker missing in more than half the frames stops
  the export. Use **--keep-sparse-arms** to inspect remaining observations.
  A sparsely observed side is flagged in the source description.
  At least one arm angle must be measurable. Missing markers, negative
  residuals and collapsed rays yield nulls. No angle is filled in.
- The JSON contains sample times, arm angles, events and measurement
  definitions. It excludes positions, filenames and capture digests.
  Handle it as private player data. Existing outputs are never replaced.
