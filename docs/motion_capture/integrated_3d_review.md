# Review a Swing Across the 3D Tools

Use this walkthrough to evaluate #17717 in **Motion Capture**. The browser
opens local files. On a phone, start in **Capture Controls**.

## Check One Playback Clock

1. Open **Review Local 3D Clip** with a linked clip. Save a view with
   [Save A](camera_views.md). Reset the camera.
2. Choose **0.1×**, **Smooth Motion** and [Segment Arcs](segment_arcs.md).
   Switch to [Paired Views](paired_views.md), pin the first frame and play.
   Check the interpolation label on both sides of a tab change. Pause
   before the next sample. All three displacements should read zero.
3. Return to **Scene**, recall A, then open **Data**. Check that recalling
   the camera leaves the frame and measured coordinates unchanged.
4. Load a [reference recording](event_comparison.md) with a different
   frame rate. Align the same event in each recording. Check the nearest
   reference frame and its time offset. Continue past the end of the
   reference and check that the reference reading disappears.

## Follow a Marker Recording Through Export

1. Select [Review TRC Markers](local_trc.md) and load
   `tests/data/motion_pipeline/golden/sample.trc`. Choose +Y and the
   complete 30-frame span. Save the JSON and open the same span.
2. Step to frame 2, open [Position Sheet](position_sheet.md) and mark P1.
   Advance, set the start and choose **Go to Pose**. The range expands
   to include frame 2. Export the sheet and inspect the recorded card.
3. In **Scene**, choose the XY camera. [Pin the pose](pose_trails.md),
   advance and return to the pin. Open **Compare Local Swing** with the
   saved JSON. With both events on frame 1, frame 2 has an offset of 0 ms.
4. Inspect the [path plane](path_plane.md). A straight path can leave
   the plane undefined. Check marker speed and angle, add a visual
   connection, then inspect the paired drawing and P1 card. The connection
   should appear in both without changing the selected sample or angle.

## Understand the Limits

At each fractional frame the orbit, fixed camera and paired projections
use one pose. Only the recording's original parent links guide interpolation.
For a unit link rotating through 90°, the midpoint radius is 1 m with
segment arcs or about 0.707 m with linear interpolation. Both are display
estimates. Near-opposite directions can require a linear fallback.

The trail, pin, table, event comparison and exported poses use recorded
samples. Reduced motion steps between samples. A display estimate can
extend beyond a projection fitted to recorded points. This review cannot
establish impact time, validate a capture or qualify forward dynamics.

## Trace the Independent Changes

The evaluation starts at `d9acd8839e`, which contains all eight merged
features. The four original review heads are retained as history alongside
the newer implementations on main. Recheck the base before integrating.

| Feature | Independent PR | Recorded Review Head | Merged Commit |
| --- | --- | --- | --- |
| Paired Views | #17708 | `12a42671b9` | `7c7090551b` |
| Event Comparison | #17710 | `f440ed22cf` | `b1d057da94` |
| Saved Cameras | #17714 | `93141b0194` | `0f6ee21987` |
| Segment Arcs | #17716 | `9241b56869` | `3405536eb0` |

The extended review uses camera trails (#17578), marker planes (#17603),
the P1–P10 sheet (#17720) and local TRC preview (#17724).

## Reproduce the Browser Checks

Run from `ui/` with the locked dependencies and Chromium installed.

```sh
npx vitest run --maxWorkers=1 src/components/viewers/useDisplayPose.test.tsx
npx vite build
npx playwright test mobile.spec.ts --workers=1 --grep 'golden TRC|saved camera|paired projections|reference timing|recorded swing sheet|a phone can rewind|marker layout|a small screen keeps the ruler|measure a local 3D angle'
```
