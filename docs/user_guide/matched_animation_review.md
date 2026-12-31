# Reviewing a Matched Swing Animation

Open **Matched Swings** at `/tools/matched-swings` and choose a run with a GIF.
The player starts paused if the browser requests reduced motion.

## Reviewing a Transition

1. Pause on the backswing. Move the frame slider or focus it and use the arrow
   keys. The **−1** and **+1** buttons step a single rendered frame.
2. Choose **Set start** on the first frame of interest. Move ahead and choose
   **Set end** on the last. Both frames are included. The band below the
   slider shows their positions in the full animation.
3. Choose a speed, for example **0.25×**, and press **Play**. From outside the
   loop, play jumps to its first frame. Inside the loop, play begins with the
   selected frame and includes its full display duration.
4. Use **Clear loop** to keep inspecting the current frame, or **Restart** to
   clear the interval and play from the beginning. Selecting another run
   clears playback settings and local marks.

## Reading the Clock

GIF time shows the start of the current frame in milliseconds and the total
encoded presentation duration. The loop duration includes the entire final
hold. The slider is spaced by frame number. Different frames can have
different durations. The clock describes the exported animation. A slowed
export or omitted samples can change its relationship to the capture clock.
The candidate marker preview uses its own frame sequence.

On slow connections the player may skip late frames to keep time. Pause
and step to inspect every image. A failed frame pauses playback when
selected. Use **Retry frame** to load it again. A missing animation leaves
the rest of the result available for inspection.
