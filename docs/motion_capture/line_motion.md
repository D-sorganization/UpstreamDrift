# Read Motion Along a Video Guide Line

In **Video Analyzer**, try a face-on clip recorded from a stationary
camera. Choose **Line** and [draw a guide](video_guides.md) across the
area where a light glove passes a dark shirt. The strip uses the video
pixels beneath that line. Drawings and other overlays stay out of it.

## Inspect a Crossing

1. Open **Line Motion**. If there is more than one line, choose its
   number. The first endpoint is the top of each column. The second
   endpoint is the bottom. The displayed coordinates use the video
   image with the origin in the upper left.
2. Pause shortly before the movement. Choose **Capture Playback**.
   The current clip plays at the player's rate. Choose **Stop and Review**
   after the glove crosses. Pausing, seeking or reaching 600 frame
   callbacks ends the capture. Only a successful capture replaces the previous one.
3. Choose **Expand Strip** to see the entire width. Read left to right
   in observation order. A streak shows where the colors changed along
   the line. Select **Change From First** to see the absolute difference
   in each red, green and blue channel from the first column.
4. Tap a column or use the slider and arrow keys. Check the time and
   interval from the preceding picture. **Show Picture** requests the
   indicated presentation timestamp on the paused player. Check the
   picture in the original video. Escape closes the expanded view
   without seeking. Hiding or editing guides clears the strip.

## Check Timing and Image Quality

This is a [time–space plot](https://imagej.net/plugins/multi-kymograph).
Each column contains 192 evenly spaced samples along the line. Sampling
uses the decoded image grid. Endpoints on its outer edges move inward
to the nearest pixel center. Use a line at least four pixels long after
that adjustment. A short line can repeat the same source pixel.

The [video frame callback](https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback)
reports media time and a presentation count. A dashed divider marks a
jump in that count. One divider can stand for several missed presentations.
It does not estimate their content or duration. Even without a divider,
the browser might never present every recorded frame. A busy browser can
run the callback after the picture has changed. The strip captures a
[VideoFrame](https://developer.mozilla.org/en-US/docs/Web/API/VideoFrame)
and checks its timestamp against the callback within one microsecond.
A mismatch discards that sample. The missed count spans the first to the
last retained presentation. The unverified count covers all callbacks
discarded for timing, including any at the start and end. These counts
can overlap. Seek results depend on the browser and codec. Browsers
without timed frame access can still use the original drawing tools.

Columns have equal width regardless of time interval. Never use the slope
to infer speed or identify an exact impact time. A change in exposure,
camera movement, a shadow or an occlusion can change the colors without
the glove crossing the guide. The strip cannot identify a body part.
It remains in browser memory and is discarded with the clip.
