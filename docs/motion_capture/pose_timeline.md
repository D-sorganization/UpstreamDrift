# Pose Timeline

In Video Analyzer, choose a clip and run **Analyze Video**. Each vertical mark
above the player is a retained detection. Height represents the detector's
frame confidence. Spacing represents elapsed time across the preview, from
its first detection to its last. A wide gap can reflect missed detections or
preview sampling. A smaller mark does not identify a swing fault.

- Tap or drag to pause and seek to the nearest available pose.
- Use **Prev**, **Next** or the arrow keys to visit detections in order.
  Home and End jump to the first and last. Use the video controls for
  continuous playback or to inspect time outside the preview.
- Set **Pose tolerance** to 8, 25 or 50 ms on either side of the video clock.
  The default is 25 ms. A tighter window hides more readings between samples.
  The signed offset is the pose time minus the player time. A positive value
  means the observation is later than the playhead.

When no detection is close enough, the playhead is dashed, the pose and
frame readings are hidden and the next step in either direction goes to the
neighboring detection. At an exact tie, the earlier pose wins. The display
never invents intermediate detector observations.

## Sampling and Limits

The synchronous endpoint accepts `POST /api/analyze/video?pose_preview=spread`.
Video Analyzer requests this mode to include both ends of the retained list.
For more than 100 detections, the preview takes 100 evenly distributed ranks
rounded down to actual indices. Smaller lists are returned intact. The
summary still uses the full analysis. Clients that omit the parameter, or
choose `leading`, retain the first 100 detections.

The timeline uses the timestamps reported by the estimator. A detector
that derives these from nominal FPS can drift on variable-rate recordings.
The browser can also round a seek to a decodable frame. A short event such
as impact can fall between preview samples. Confirm the event in the original
footage before interpreting a nearby pose.
