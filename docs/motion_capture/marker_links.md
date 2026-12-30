# Draw Reusable Marker Connections

Open a [local 3D clip](slow_motion_review.md) with at least two points.
In **Marker Links**, pick **From Marker**, then **Connect To**.
Choose **No connection** to remove that marker's outgoing link.
The change applies immediately to the 3D scene and leaves the frame,
review range, original recording and position table alone.

## Sketch a Club or Shoulder Line

For an example with markers labelled Tip, Grip and Wrist, connect Tip
to Grip and Grip to Wrist. Inspect the line through the downswing.
For a shoulder line, connect one shoulder marker to the other. Use
the marker protocol to identify each point. A drawing cannot establish
joint centres, a shaft axis or a rigid body from marker names alone.

Each marker can point to one parent. Several markers may point to the
same parent. A connection that loops back to its starting marker is
rejected. Disconnect the previous link first to reverse a line.

## Try a Second Recording

**Save Link Template** downloads a local JSON file of names and
connections. Check for personal information in labels before sharing.
The template omits positions, timing, file paths and video. Open a
second recording and choose **Load Link Template**. The complete set
of names must match exactly, including case. File order can differ.
Verify that identical names describe the same placements in both sessions.

The size limit is 256 KiB. An invalid template leaves the current links
intact. **Undo Link Edit** steps back through up to 20 changes, including
a template load. **Restore Original Links** returns to the recording's
own connections. Closing the panel keeps the active drawing. Replacing
the clip clears it.
