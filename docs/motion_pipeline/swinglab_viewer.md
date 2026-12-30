# SwingLab Viewer

An offline WebGL page for recorded swings: one HTML file, no server, no network.
Build it from the repository root, then open or share only the resulting file:

```bash
node src/motion_capture/swinglab_viewer/build.mjs SwingLab_Viewer.html
```

The [RW3 viewer](rw3_quickstart.md) remains the tool for channel plots, statistics
and CSV export. Both read files with the same parser.

## Reading a Swing

- Open or drop an `.rw3` file with X, Y, Z channels and known units. A failed import
  keeps the previous swing on screen.
- Drag to orbit and scroll to zoom. The vertical axis is assumed to be +Z.
- Hover a trace or the status rail to see the frame, time, position or gap.

## Course Backdrops

The **Backdrop** selector switches between **Studio Dark** (default), **Studio Light**
and **Parkland Fairway** without reloading. Parkland Fairway is a lightweight procedural
environment — an equirectangular sky dome with a distant tree line, a mowed-stripe fairway
plane and a green with flag at the horizon — built from synthetic canvas textures, with no
network or private capture data. The choice persists in `localStorage`
(`swinglab.backdrop.v1`) and is restored on the next open; an unreadable stored value
falls back to Studio Dark.

## Gaps Are Never Drawn as Measured

A trace ends at a missing frame and a new one starts at the next measured frame. A
joint without a measurement is hidden, with every bone that needs it.

| Rail Color    | Meaning                                                   |
| ------------- | --------------------------------------------------------- |
| Green         | Every selected joint was measured                         |
| Amber stripes | A gap of 1 to 5 frames with measurements on both sides    |
| Red           | A longer gap, or one at the start or end of the recording |

The rail shows the worst joint unless one is selected. **Next gap** jumps to the next
break and wraps to the first.

## Checking a Capture

Open **Validation Inspector** and select a joint on the rail. The default follows
the joint with the worst gap status. The inspector counts missing XYZ positions
across all joints and frames, and counts nonfinite cells across all columns.
Playback can use a fallback rate. The inspector shows only the recorded rate.

- **Max link drift** is the largest peak-to-peak change in distance between
  connected body sensors with at least two joint observations. Club links are
  excluded. Sensor placement and joint motion can both change this distance.
- **Peak residual** uses nonnegative `Residual` samples in the file's length
  units at observed positions. A missing channel reads **Unavailable**.
- **Triad** shows the raw included angle and virtual edge lengths at the
  current frame. Following the [motion pipeline](../../src/shared/python/motion_pipeline/pose_contracts.py),
  multiply each RW3 direction column (Xx through Xz and Yx through Yz) by
  100 mm before any correction. An orange joint marks a squared length ratio
  outside 1 ± 0.0001 or an absolute dot product above 0.0001 in unit-edge
  coordinates. A zero edge has no angle. Missing channels give no verdict.

Choose perpendicular **Up** and **Target** directions from the recording setup
and click **Confirm Axes**. The blue arrow shows the target in capture coordinates.
The camera and floor keep their original orientation. Changing either direction
or opening another capture clears confirmation.

**Path** is the angle of the Club sensor's displacement from the previous to
the next frame, projected onto the horizontal plane. Positive angles run from
target toward up × target. Endpoints, gaps and zero horizontal motion have no
path. **Sway** measures Pelvis displacement along the target from frame zero
in millimetres. Both positions must be observed. These readings describe
sensor motion and require no interpolation or anatomical calibration.

Run `node --test tests/unit/motion_capture/swinglab_inspector.test.mjs` to
check the synthetic geometry, missing samples and sign conventions.
