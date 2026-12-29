# Compare Joint Angles Within a Frame

1. In Video Analyzer, load and analyze a video. Move to a measured frame.
2. Open **Analysis Results** and select **Paired angles**. Use **Frame bars**
   to return to the original view.
3. Read the circle as the first side and the diamond as the second side.
   The markers occupy separate rows so equal values remain visible. Each
   joint has the same horizontal scale, from 0 to 180 degrees or 0 to π
   radians. The center tick is 90 degrees.
4. Leave **Lead side** unassigned for right minus left. To read trail minus
   lead, select the golfer's lead side explicitly. For example, with the
   right side leading, a left elbow of 140° and right elbow of 120° gives
   +20°. Verify anatomical sides against the recording, particularly for
   mirrored clips.
5. Change units or move to a different frame. The layout and choices stay
   with this clip even if you close the results drawer. Loading a new clip
   starts with frame bars and no assigned lead side.

## Interpretation

The panel reads the analyzer's included angles, in radians, at the current
sample. A straight elbow reads 180°. The display computes the signed
difference before rounding. Missing values and readings outside the range
show a dash. One side can still be read if the other side is absent.
An unreported difference cannot establish symmetry.

The confidence is for the whole frame. It does not measure the accuracy of
any individual angle. The shoulder–hip line angle is a separate image-plane
quantity. Camera position, depth estimates and occlusion can affect the
values. Avoid treating differences as clinical ranges or targets.
