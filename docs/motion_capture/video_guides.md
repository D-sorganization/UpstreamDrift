# Draw Video Guides

Choose a local recording in Video Analyzer. The controls under the player
become available after the clip metadata loads. Drawing does not require
running the pose estimator. No guide is sent to the server.

Choose a color and a tool. The player pauses while you mark points.

| Tool | Placement order | Readout |
| --- | --- | --- |
| Line | First endpoint, second endpoint | Inclination to the image horizontal, from 0° to 90° |
| Circle | Center, point on the rim | Radius in intrinsic video pixels |
| Angle | First endpoint, vertex, second endpoint | Smaller angle at the vertex, from 0° to 180° |

Tap or click inside the picture. The player ignores the empty margins.
For keyboard placement, use the arrow keys and press Enter or Space
to accept each point. Hold Shift with an arrow for single-pixel motion.
Escape or **Cancel** discards the unfinished guide. Adjacent points
must be at least one video pixel apart.

After placement, resume playback to compare the movement against a
fixed reference. **Hide Guides** and **Show Guides** toggle the layer.
**Undo** removes the most recent guide. Replacing the clip or leaving
the tool clears the drawings. A change in the decoded video resolution
also clears guides because the original pixel grid no longer applies.

## What the Numbers Mean

The overlay uses the displayed video's intrinsic width and height, with
the same centered fit as the player. Pixel coordinates keep the same
meaning when the window changes size. The clip's perspective, camera
motion and lens distortion still affect projected angles. A camera
rotation can change a line's angle with the screen horizontal.

Use a steady viewpoint. For example, mark the shaft at setup and compare
its projected position while scrubbing forward. A guide stays fixed
relative to the image throughout the clip. Measuring a joint angle in
three dimensions requires additional calibrated data.
