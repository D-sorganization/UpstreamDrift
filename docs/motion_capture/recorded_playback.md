# Reviewing High-Rate Recordings

In **Motion Capture**, select a recording or import a C3D file. On a phone,
open **Capture Controls**. The viewer loads sample zero, keeps the recording
separate from incoming live poses and shows the selected frame's timestamp
in milliseconds. Select **Return to source** to follow live data again.

## Reviewing a Delivery

1. Drag the frame slider near the delivery. The pose, frame number and time
   follow the drag. Seeking pauses playback. If the server refuses a seek,
   the viewer returns to the last accepted sample and shows a message.
2. Use the previous and next buttons to inspect consecutive samples, even
   on a display that cannot refresh at the camera's frame rate.
3. Choose 0.125×, 0.25×, 0.5× or 1×. Play resumes from the displayed sample.
   The final sample runs for one sample period before the recording loops.
4. Pause holds the last displayed pose. Stop returns to frame zero.
   Hiding the tab pauses playback.

Frame indices are zero-based. For a 360 Hz recording beginning at zero,
sample 475 is at 1,319.44 ms. This example makes no inference about impact.
Timestamps are read from the recording. The elapsed-time clock assumes a
uniform sample rate, so variable-rate recordings may run at uneven speed.

## Timing and Requests

At each refresh, the clock selects the latest whole sample due at the
recorded rate times the chosen speed. Fast playback can skip samples on
screen. No joint measurements are interpolated. When a read is slow, the
viewer holds the last confirmed pose and restarts its clock at the requested
sample on receipt. A failed read pauses with a message. Select the recording
again to retry.

Deploy the UI and API together. The player reads
`GET /api/tools/motion-capture/frames/{recording_name}` with inclusive
`start` (default 0) and `count` (1–120, default 60). The response ends at
the last stored observation and may be empty. The player keeps up to six
windows and reads one at a time. A seek can cancel a pending read. The
single-frame route remains available to existing clients.
