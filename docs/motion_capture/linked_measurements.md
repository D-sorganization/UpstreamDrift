# Link Video and Measurements

In **Video Analyzer**, choose a film and select **Link measurements** in the
header. Load a [GolfMetrics JSON export](trace_review.md) from the same swing.
This view runs locally. The separate **Analyze Video** action still sends a
file to the configured analysis service.

## Align Clocks

1. Confirm the source, calibration, channel definition and units. Pick a
   recorded event you can identify on camera. Move the video slider to that
   instant and choose **Set first**. This assumes equal clock rates.
2. For a different rate, choose a later event and set the second pin. Only
   the interval between the pins is used. The rate is elapsed recording
   seconds divided by elapsed video seconds. A 0.5× fit maps two seconds of
   film to one second of measurements. Playback speed is independent.
3. Find a third event on film. Pick its name and use **Check event**. A
   positive residual means the observed video position came later than
   predicted. This check leaves the fit unchanged. A small residual at one
   event cannot certify synchronization. Setting the first pin resets the fit.

The two-pin fit uses the [capture rig](capture_rig.md) rate limits of
0.25× to 4×. Avoid pins close together. A single misidentified frame changes
the measured rate more over short intervals. The tool cannot detect edited
clips, variable retiming, camera exposure or conflicting event conventions.

## Read the Trace

Choose a scalar signal. Drag across the plot, use the slider arrow keys
to step by recorded samples, or seek the earliest minimum or maximum in
the aligned interval. The horizontal axis is in video seconds. The cursor
follows the requested position while paused. Where supported, the browser
also reports the presented frame timestamp. Several measurements can share
a frame. During playback, the chart follows presented frames with a media
clock fallback.

**Maximum step** is in recorded milliseconds. Use a threshold just above
the expected spacing including jitter, such as 6 ms for a steady 240 Hz
source. The default 10 ms is adjustable. Larger steps and null observations
break the line. A dot shows the nearest actual value within half a step.
The sample offset is recorded sample time minus the mapped cursor time.
Missing values remain unavailable. There is no interpolation.

Use **Use position** to return a chosen time to the main player. Closing
and reopening keeps the local session for this movie. Remove the file
or replace the video to clear it. Reloading the page ends the session.

## Verification

Run `npm run test:run -- video/signals traceReview VideoAnalyzer` from `ui`.
Choose pins with known timings. Confirm the residual on an independent
event, inspect a missing sample, and check that returning a selected time
leaves the underlying media unchanged.
