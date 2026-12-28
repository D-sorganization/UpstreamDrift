# Trace Motion in a Swing Video

Select a local video in **Video Analyzer**. Choose **Trace motion** under the file name. On a phone, open **Controls** first. The preview pauses the original player and starts at its current time. Tracing uses the local recording. It never requires a pose analysis request.

## Mark a Path

1. Choose **Clubhead**, **Hands** or **Head**. Decide which visible point you will follow, such as the center of the glove logo. Keep using that point in each image.
2. Pause and tap the image. The readout gives the location in intrinsic video pixels. You can also focus the picture with Tab, move the cursor with the arrow keys and press Enter. Hold Shift for one-pixel steps.
3. Choose a time step and move forward. Place another mark. If the point is hidden or blurred, leave a gap.
4. Use **Previous mark** and **Next mark** to revisit points on the selected track. Mark again at the same player millisecond to replace a point. **Remove mark** affects the current track only. **Undo** reverses up to 50 edits across tracks. A clip supports up to 300 observations.
5. Scrub back and play at a slower rate. **History** controls the elapsed time shown behind the playhead. Choose **All past** for the complete path up to that time. Try **Points only** for sparse observations and **Selected track only** to isolate one path.

The clubhead uses a solid line, hands use dashes and the head uses short dots. A line connects observations up to 100 ms apart. Lines are drawing aids. No intervening positions are measured or estimated. During a seek the preview hides the trace until the player has the requested image.

## Save and Interpret the Measurements

**Export CSV** includes every mark, regardless of the display filters. Columns give the track, player time rounded to the nearest millisecond, horizontal and vertical coordinates, and the image width and height. The origin is at the top left. X increases to the right and Y increases downwards. Coordinates retain fractional pixels in the file. The screen rounds them for readability.

The CSV omits the video, file name and image data. Closing the tracing dialog keeps the marks for that clip on the current page and leaves the original playhead in place. Export before switching clips or leaving the page. Changing the decoded resolution clears the points because their grid has changed.

Use a stable camera. Apparent paths depend on perspective and camera motion. A time step can display the same decoded frame, and the player's clock can differ from swing time in slow-motion recordings. Pixel paths alone cannot establish 3D club delivery, physical speed or ball contact.
