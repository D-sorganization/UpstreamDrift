# Reverse a Swing or Replay It Out and Back

Open a [local 3D clip](slow_motion_review.md) with two or more samples.
Set the start and end around the part of the swing to inspect.

## Follow a Motion Back to Its Origin

Pick **Reverse** under **Playback Direction**. Play starts at the current
recorded frame. If you are already at the start, playback begins at the
marked end. It stops on the first selected sample. **Repeat** holds that
sample for one recorded interval before jumping back to the end. The
viewer never draws a line of motion across that jump.

Select **Out and Back** to follow the motion through the marked end and
back to the start. Turn on **Repeat** for a continuous loop. For a range
from frame 4 to 6 the order is 4, 5, 6, 5, 4, 5 and so on. A slow screen
can miss samples. Pause and use the step buttons to check every one.

## Check the Clock

**Smooth Motion** draws an estimate between recorded frames. Even in
reverse the table uses the earlier sample in recording time. For example,
between frames 5 and 6 it shows frame 5. Pause snaps to that reading.
A pause or speed change on the way back retains the return direction.
Scrubbing or adjusting the range starts a fresh pass.

Manual steps follow recording order. Reduced motion keeps the manual
buttons and omits automatic playback. A new clip opens in Forward.
The playback direction does not change timestamps, measured positions
or the physical direction of the original swing.
