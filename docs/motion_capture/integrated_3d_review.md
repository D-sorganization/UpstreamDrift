# Review a Swing Across the 3D Tools

The local 3D review combines the camera views, paired projections,
segment arcs, local reference comparison, marker preview, position sheet,
trails, marker links, speed plots, [marker angles](marker_angle.md),
path planes, reverse replay and a
pinned time ruler. Try the following sequence on a clip with at least one moving parent and child.

1. In **Motion Capture**, open **Review Local 3D Clip**. On a small screen
   open **Capture Controls** first. Save two [camera views](camera_views.md).
   Recall them at one paused frame. Check the table for the same values.
2. Set a short range around the action and choose **Repeat**, **0.1×**,
   **Smooth Motion** and **Segment Arcs**. Compare the shape of a rotating
   link with the [linear alternative](segment_arcs.md). The arc choice
   needs a clip with at least one link. Both views count any links
   that had to be drawn straight.
3. Select [Paired Views](paired_views.md). Adjust the target direction
   manually and pin a recorded sample. The two drawings share the orbit
   view's display pose. The dashed pose and the displacement readout use
   recorded data. Select **Left-Handed** for a left-handed golfer.
   Leaving Paired Views clears its pin and choices. Saved cameras stay
   until another clip opens.
4. Load a [second local recording](event_comparison.md). Mark comparable
   events, ideally with independent contact evidence. Verify the offset
   at the nearest recorded reference frame. Continue beyond the reference
   duration and check that its reading disappears.

## Review Both Sides of a Marked Event

1. Pause at a recorded event and [pin the time ruler](time_ruler.md).
   Choose a short interval around zero. Enter a signed offset and check
   where the frame actually lands.
2. Choose [Reverse](reverse_replay.md) or **Out and Back**. The recorded
   clock still runs from capture start. The speed reading at any given
   frame comes from its preceding interval in the original recording.
3. Pin the focus marker in **Paired Views**. Turn on **Joint Guides**
   and inspect the marker on either side of zero. Each scale bar spans
   one grid interval. Pause to compare the crosshairs with measured
   positions. The time ruler and paired pin can reference different
   moments.

## Check a Marker Export

1. Use [Review TRC Markers](local_trc.md) with the 30-frame example.
   Choose +Y and the intact span. Save the JSON and open the same span.
2. Under **Camera**, select XY. Pin a marker, step forward and return to
   the pin. The [fixed-plane trail](pose_trails.md) shows recorded points.
3. Mark selected frames in the [position sheet](position_sheet.md).
   Change the playback range, then choose **Go to Pose**. The interval
   expands to include the mark.
4. Load the saved JSON as the reference with both events at frame one.
   Check that both clocks agree. Open [path plane inspection](path_plane.md)
   on a sufficiently long range. A short straight path may have no unique
   plane. Keep that result visible when evaluating a capture.

## Change a Drawing Without Changing a Measurement

1. Choose [Marker Speed](marker_speed.md), select a marker and go to the
   fastest recorded interval. Pin the pose in Paired Views and mark it
   on the position sheet.
2. With [Marker Links](marker_links.md), connect two markers. Check the
   paired drawings and marked card. The pin, frame, range and speed stay
   put. The 3D orbit, fixed planes and saved sheet also use these links.
3. Save the template, undo the connection and load it again. The original
   skeleton still drives segment arcs. A visual link never constrains the
   estimated motion. TRC markers without a parent keep linear interpolation.

## Reproducible Geometry Check

The following synthetic clip contains a single unit link. It is a test
of geometry, unrelated to any player's performance.

```json
{
  "schema_version": "kinematics-3d/1",
  "frame_rate_hz": 2,
  "up_axis": "z",
  "joints": [
    { "name": "Grip", "parent": null },
    { "name": "Tip", "parent": "Grip" }
  ],
  "frames": [
    [
      [0, 0, 0],
      [1, 0, 0]
    ],
    [
      [0, 0, 0],
      [0, 0, 1]
    ]
  ]
}
```

With a zero-degree target, pin frame 1 and focus on Tip. The face-on
arc maintains the radius while the straight line cuts across it. At
frame 2 the along-target change is −1 m and the upward change is +1 m.
The recorded tip speed over this interval is 2√2 m/s (about 2.83 m/s).
The estimate uses the chord between samples even during arc playback.
Reduced motion skips estimated frames entirely. The paired grid keeps
the recorded bounds, so a wide estimated arc can leave the visible area.

## Compare a Marker Angle Across Views

Open **Marker Angle** and choose the two endpoints and the vertex.
Pin an angle at a recorded frame and pin the ruler at the same frame.
Jump to the maximum angle in the selected range. Read the time offset.
Changing the target direction or drawing a link changes the picture.
The selected points and their 3D angle should stay the same. Toggling
the angle panel keeps its pin. Changing a marker clears the angle pin
and leaves the time ruler in place.
