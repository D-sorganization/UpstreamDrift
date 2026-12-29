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
