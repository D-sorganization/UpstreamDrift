# Mark and Export a Ten-Position Swing Sheet

Open a local 3D clip and choose **Position Sheet**. The ten cards use the
[project phase names](../development/capture-o-video/comparison-protocol.md).
No percentage of clip duration determines a mark.

## Mark the Swing

1. Pause or step to an identifiable sample. Select its card, then press
   **Mark Position**. Start with P1 Address, P4 Top of Backswing, P7 Impact
   and P10 Finish if you can identify them.
2. Fill in intermediate positions as evidence allows. Marks must be in
   chronological order. Skip a position if two events fall between the
   same samples. Correct an existing mark by selecting another frame and
   marking that card again.
3. Choose **Go to Pose** to return to any mark. The review range expands
   when needed. **Remove Mark** clears only the selected card.
4. Choose the horizontal direction. It names the capture axis that points
   right. Each card uses the same full-clip scale. When the target lies
   along +X, pick +X to see a right-handed golfer face-on and −X for a
   left-handed golfer. Pick −Y in Z-up clips or +Z in Y-up clips to look
   down the line. Verify the capture axes before interpreting the view.

## What Each Position Means

The sheet shows the cue for the selected card. Lead and trail mean the
side nearer to and farther from the target, so the cues suit either hand.

| Position | Name                            | Look For                                      |
| -------- | ------------------------------- | --------------------------------------------- |
| P1       | Address                         | Set up and still, before the club moves       |
| P2       | Takeaway                        | Shaft parallel to the ground going back       |
| P3       | Mid-Backswing                   | Lead arm parallel to the ground going back    |
| P4       | Top of Backswing                | End of the backswing                          |
| P5       | Early Downswing                 | Lead arm parallel to the ground coming down   |
| P6       | Shaft Horizontal Down           | Shaft parallel to the ground before impact    |
| P7       | Impact                          | Club meets ball                               |
| P8       | Shaft Horizontal Follow-Through | Shaft parallel to the ground after impact     |
| P9       | Mid-Follow-Through              | Trail arm parallel to the ground after impact |
| P10      | Finish                          | End of the swing                              |

Coaches differ slightly on P2, P5 and P9. Agree on the cue before
comparing sheets from two people.

## Read and Share

Frames start at one and time starts at zero. At 200 Hz, adjacent marks
differ by 5 ms. If P7 is marked, negative offsets precede that sample.
A coach-selected frame is only an estimate of contact. Smoothing changes
the drawing between samples. The sheet always uses a recorded frame.

**Save Sequence SVG** exports a two-row vector sheet with missing poses
identified. It omits file names and joint names. Pose shapes and times
can still reveal personal movement information. Review sharing permission
first. Collapsing the sheet keeps its marks. Replacing the clip or leaving
the viewer clears them. The exported sheet is a static record.
