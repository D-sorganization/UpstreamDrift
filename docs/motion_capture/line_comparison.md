# Compare Two Lengths on a Swing Video

In **Video Analyzer**, pause a clip from a fixed camera. Try two strips
of tape on the same flat practice board facing the camera squarely.

1. [Draw a line](video_guides.md) along each strip. Give them distinct
   colors. Choose **Compare Lengths**. Match the two line numbers to the
   numbered guide list. Changing the reference to the comparison line
   swaps their roles.
2. Set **Endpoint radius** to the distance in image pixels by which you
   think each click could be off. Two pixels is an example, not a measured
   precision. Increase it to account for blur or a small screen. The
   marks at the ends of the bars show how much the lengths could vary.
3. Read the second span as a percentage of the first. Check whether the
   shorter line could actually be as long as the other one. Try zero
   radius to see the influence of your placement assumption alone.
4. For a physical estimate, confirm that both lines lie in one plane
   parallel to the camera sensor. Enter the measured length of the
   reference in centimeters, inches, millimeters or meters. Use a
   decimal point or comma and omit thousands separators. Changing the
   unit clears the entry. Choosing a different pair resets the plane
   check and known length.
5. **Close** or Escape keeps the comparison available for these guides.
   Starting another drawing, hiding guides, undoing a mark, changing
   image dimensions or replacing the clip clears the settings.

## Check the Calculation

The frame is the displayed image grid before scaling to the window.
For two points on a line use their Euclidean pixel distance. Let R and T
be the reference and comparison distances. Each endpoint can move
independently within a disk of radius r. The triangle inequality bounds
each length change by 2r. With a positive scale K the three results are

- Central estimate = K × T / R
- Lower limit = K × max(0, T − 2r) / (R + 2r)
- Upper limit = K × (T + 2r) / (R − 2r)

Use K = 100 for percent or the known length for the physical estimate.
If R ≤ 2r the result is unavailable. Ordering uses the limits before
rounding. Near 100% an earlier display rounded a 11999 to 12000 ratio
to apparent equality. Extra digits or a directional label now preserve
the distinction. The placement range is a sensitivity check. It carries
no probability and excludes uncertainty in the reference length.

With R = 100 px, T = 50 px and r = 2 px, expect 50% and an approximate
range of 44.2% to 56.3%. At r = 12.5 px the upper bound reaches 100%.
Run the guide tests from `ui` with
`npm run test:run -- src/components/video/guides`.

## Check the Camera

[Kinovea's line calibration guidance](https://www.kinovea.org/help/en/measurement/calibration.html)
describes the parallel-plane requirement. Do not use a club behind a
golfer as a ruler for hand travel, stance width or body dimensions.
Perspective, zoom, stabilization, lens distortion, parallax and changes
in depth can invalidate the estimate. The software cannot verify the
plane or camera settings. Without that evidence use the pixel view
only. No camera profile, body model, elapsed time or speed is inferred.
