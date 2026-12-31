# Timed Force Overlays

In Video Analyzer, analyze a clip, enable the force overlay and use **Force scale**
to change arrow length. The magnitude stays in physical units. The camera grid
must match the decoded video size. A cropped, mirrored or rotated copy needs
its own calibration, even if the pixel dimensions happen to match.

## Set up the Recording

The host needs to register the exact clip in its video overlay store under the
filename returned by analysis, with a camera and a force series. Give each
recording a unique filename. The filename alone cannot establish identity.
Use the existing reference registration for a different force clock or world
frame. Without one, the series must already use the video clock and camera
world coordinates. Video analysis alone cannot measure ground reaction force.

## Check a Dropped Detection

Suppose three video frames occur at 0, 40 and 75 ms. The pose detector misses
the middle frame. The second pose must use the projection at 75 ms. To inspect
the same request with an authenticated API client, send a POST to
`/api/overlays/video/swing.mp4/timed-glyphs?scale=1&kinds=contact` with JSON

```json
{"times_s": [0, 0.075]}
```

The endpoint accepts 1–100 strictly increasing nonnegative finite seconds.
Each result uses the existing projected glyph schema. Compare the second row
with `/api/overlays/video/swing.mp4/frames/2/glyphs?scale=1&kinds=contact`
when the registered video has those exact frame times. Frame-number clients
retain their usual FPS fallback.

The player fetches one preview per analysis and scale, then looks up rows locally.
Between samples the existing force series can interpolate across a gap of at
most 100 ms. A time outside the known video span, outside force support or in
a longer gap has an empty row marked `no_frame_at_time`. No previous arrow is
held in its place. Some detectors round pose times to 1 ms, so a pose up to
0.5 ms outside the video span uses the nearest end. An unknown source returns 404 and a missing camera returns 409.
