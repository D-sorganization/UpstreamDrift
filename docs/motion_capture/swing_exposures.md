# Review Swing Motion in One Picture

Use **Video Analyzer → Swing Exposures** to ask where a player moved
between two visible positions. For example, try a face-on view with
a fixed camera. Play to the end of the takeaway and open the tool.
The player pauses. Closing the tool leaves the player at the same time.

## Try Three Views

1. Start with five pictures at 40 ms spacing. At an end time of 820 ms,
   these are requests for 660, 700, 740, 780 and 820 ms. An early playhead
   starts the review with the first complete interval. Short clips start
   with closer spacing or fewer pictures. You can edit all three choices.
2. Choose **Weighted Blend**. At 60% history, each of four earlier
   pictures contributes 15%, and the end contributes 40%. Set history
   to zero to see just the last picture. At 100% the end drops out of
   this blend.
3. Choose **Darker Detail** for a dark shaft against the sky or
   **Lighter Detail** for a white glove against a dark shirt. Each earlier
   picture is applied in time order over the last picture with the chosen
   opacity using the corresponding canvas blend operation. At 100% these
   views retain the minimum or maximum of each color channel across all
   pictures, including the end. They can combine colors from different
   instants in a single pixel.
4. Inspect each thumbnail before interpreting a streak. Return to
   **Composite** to save the PNG with its individual pictures, requested
   times, blend and strength. Keep the sheet private. It contains the
   original scene, including people and background details.

## Check the Evidence

The times are requests to the browser decoder in whole milliseconds.
A separate local video element seeks to each request. The clip must be
longer than 5 ms and the last request must precede the end of the clip.
Changing the interval cancels the earlier decode. The blend controls
reuse the decoded pictures, limited to 1,280 pixels on the longest edge.
The sheet is 1,200 pixels wide. Enlarging a still adds no detail.

At 30 frames per second, pictures are usually about 33 ms apart. Two
5 ms requests may show the same picture. Check that the background is
stationary and the hands are distinguishable in adjacent views. A moving
camera, rolling shutter, occlusion and motion blur can all create or hide
a streak. Use the result as a visual prompt. It cannot measure speed,
depth, joint angle, impact time or the path of a tracked point.

The tool reads the selected local clip without starting a server analysis.
It does not add pose estimates, drawings or force overlays from the player.
