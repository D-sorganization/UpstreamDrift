# Align Swing Stills

Choose **Video Analyzer → Align Swing Stills**. On a phone, open
**Controls** first. Use this when the views look similar but the camera
roll, image size or framing differs. It cannot transform a face-on view
into a down-the-line view.

## Select the Same Swing Event

1. Open the reference video in A and the player video in B. Seek to a
   comparable moment in each and choose **Pin A** and **Pin B**.
   Pinning pauses playback and copies the decoded picture. The displayed
   time is the video player's clock in seconds. It does not certify impact.
2. In each picture, mark two widely separated landmarks in the same
   order. For a stance-relative comparison, try the lead heel and then
   the trail heel. For a framing check, use two stationary scene marks.
3. Mark a third, distinct landmark such as the center of the grip.
   Tap the picture or focus it and use arrow keys. Each key moves the
   cursor eight pixels, or one with Shift. Press Enter to place the mark.
   Select **Anchor 1**, **Anchor 2** or **Check** to correct one point.
4. Vary **B Opacity** and toggle **Check Marks**. A stays visible
   outside B. Choose **Change A** or **Change B** to repin one frame.
   Changing the video also clears that side's marks.

## Interpret the Gap

The overlay translates, rotates and uniformly scales B to match A's
first two points. It cannot reflect or stretch one axis independently.
The third point has no effect on the fit. The circle is the reference
check, the square the transformed player check. The displayed separation
is their straight-line distance in A's still pixels and as a percentage
of A's anchor span. Each picture retains its aspect ratio to the nearest
pixel, downscaled to a maximum long edge of 1,440 pixels.

For example, a 10 pixel gap on a 200 pixel span reads 5%. Anchors must be
at least 12 pixels apart. A check within one pixel of an anchor is rejected.
Those guards prevent unstable or repeated inputs. They establish no
measurement accuracy. Try moving each mark by a few pixels and compare
nearby frames. Perspective, camera motion, timing, stance width and
placement all affect this comparison. Aligning the heels removes the
visible difference in stance width by design. Avoid using the result
as a physical distance, joint angle or score of swing quality.

## Keep Media Local

This comparison uses independent browser video players. Closing it
clears both videos and their stills. The separate **Analyze Video**
command in the main player sends its selected clip to the configured
service.
