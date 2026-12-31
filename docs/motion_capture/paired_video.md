# Comparing Two Local Swing Videos

In **Video Analyzer**, choose a player video, then choose **Compare Videos**
and select a reference. On phones, open **Controls** first. Both clips play
muted during review. The second file stays in the browser. Selecting it does
not run pose analysis.

## Finding the Same Moment

1. Use each video's controls to find one clearly visible event. For example,
   mark the last frame of the backswing before the hands change direction.
   Use the same definition in both clips.
2. Adjust the media clock by 5 ms at a time if useful. Press **Mark A** and
   **Mark B** to store the two positions. Moving a video later does not
   change its saved mark until you press the corresponding button again.
3. Select **Link Videos**. Zero is the pair of manual marks. Negative
   numbers are before the marks, positive numbers after. The slider covers
   only the interval both clips can show.
4. Select **Review Speed** while paused. Play both clips or scrub to a time
   of interest. **To Marks** restores zero. **Edit Marks** makes the players
   independent again. **Close Review** returns to the original player.

## Interpreting the Clocks

Each heading shows the media clock in seconds. Where the browser provides
video frame callbacks, **Frame** shows the presentation timestamp of the
last frame sent to the compositor. These numbers can differ. A 5 ms seek may
leave a 25 fps recording on the same frame for several steps.

The linked view plays each clip at the same selected rate. The player
clock drives the comparison. The reference seeks to catch up or drop back
if the difference exceeds 50 ms. Linked seeks and pauses set both clocks
from the same offset. Neither clock can recover information absent from the
recording. Check the frame timestamps while paused. Manual alignment
does not detect contact, correct camera perspective or account for footage
recorded in different slow-motion modes.

## Validation Example

Mark A at 0.750 s in a three-second video and B at 2.250 s in a four-second
video. The slider should run from −750 ms to +1750 ms. At −5 ms the two
media times are 0.745 s and 2.245 s. At the end they are 2.500 s and 4.000 s.

Run the focused tests from `ui` with
`npm run test:run -- VideoComparison VideoAnalyzer VideoPair pairTransport reviewClock`.
