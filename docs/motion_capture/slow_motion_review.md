# Slow Motion and Frame Review

Open **Motion Capture → Review Local 3D Clip**. On a phone, first open
**Capture Controls**. A JSON clip up to 32 MiB opens in the same viewer as a
3D kinematics tool result. The browser reads this file locally. Existing
capture and C3D upload controls remain separate.

1. Scrub to the start of the movement and choose **Set Start**. Scrub to
   the last frame of interest and choose **Set End**.
2. Choose **Repeat**, a speed, and **Play**. **Reset Range** restores
   access to the whole clip. The frame numbers start at one. The displayed
   interval is the elapsed time between the two selected samples.
3. Use **Smooth Motion** to blend positions for display. **Pause** or step
   to see a recorded sample. With reduced motion enabled, step through the
   recording one frame at a time.

## Reading the Scene

Time comes from the sample rate, independent of screen refresh. For example,
a 360 Hz clip at 0.1× advances 36 recorded frames per second. Repeat holds
the last pose for one sample period before returning to the first.
The scene fits the whole trajectory once. Coordinates in the table are
source metres in the original axes, even for Z-up recordings.

Between frames the scene can linearly interpolate Cartesian coordinates.
The table stays on the preceding sample. Interpolation can shorten a segment
or miss curved motion. Use recorded samples for measurements. The viewer
does not detect impact, estimate forces, fill gaps or change source data.

## Try a Three-Frame Clip

Save this synthetic example as a JSON file. Each frame must contain one
finite XYZ triplet in metres per joint, in joint order. Use a constant
sampling rate and either Y or Z up. Do not substitute zero for missing
markers or concatenate discontinuous windows.

```json
{
  "schema_version": "kinematics-3d/1",
  "frame_rate_hz": 5,
  "up_axis": "y",
  "joints": [
    { "name": "Grip", "parent": null },
    { "name": "Club Head", "parent": "Grip" }
  ],
  "frames": [
    [[0, 1, 0], [-0.6, 0.2, 0]],
    [[0, 1, 0], [0, 0, 0]],
    [[0, 1, 0], [0.6, 0.2, 0]]
  ]
}
```
