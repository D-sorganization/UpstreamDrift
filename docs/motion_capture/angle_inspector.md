# Swing Angle Inspector

Open **Video Analyzer**, analyze a clip and choose **Inspect angles** below the analysis button. On a phone, open **Controls** first. The inspector is available for time-ordered pose results with at least one valid angle. It opens on the observation nearest the paused player and keeps the analysis it opened with. If a newer analysis finishes meanwhile, a note asks you to reopen it.

## Compare Two Poses

1. Choose a primary angle, such as the left knee. Choose a second angle or **Single curve**. Use the golfer’s anatomical left and right. Verify orientation on mirrored recordings.
2. Move across the plot or press the arrow keys to step by one observed pose. Home and End go to the first and last observations. The preview seeks independently of the original player.
3. Select **Pin pose** at a position you recognize, such as address. Move to another observation and read the change. The calculation subtracts the pinned reading from the current reading before rounding.
4. Optionally check **Coach range** and enter two bounds in degrees. The shading follows both curves and converts with the scale. It is a visual reference you define. No performance score is assigned.
5. **Use this pose** seeks the original clip to the selected time. **Close inspector** and Escape leave that player paused at the original time. Reopening starts a new comparison.

## Interpret the Plot

Each dot is a detector estimate in the analysis preview. The preview can contain fewer samples than the original video. Distances on the horizontal axis reflect seconds from clip start. Lines break across missing observations and intervals longer than 100 ms. That threshold controls drawing only. No interpolation, filtering or peak detection is applied.

The axis spans 0–180° or 0–π radians. Straight limbs approach 180° under this included-angle convention. A lower knee angle therefore describes more bending. The shoulder–hip line angle uses the detector’s image coordinates. It cannot establish anatomical axial rotation. Camera placement, occlusion, perspective and the detector’s coordinate conventions affect readings. Compare like setups and check the footage first. Frame confidence describes the whole pose and cannot validate an individual joint.

## Export the Comparison

**Export CSV** saves the preview locally in its original time order. The first three columns give elapsed seconds, frame confidence from 0 to 1 and a flag equal to 1 on the pinned row. Each selected detector field follows in selection order with its value and signed change. Suffixes identify degrees or radians. Detector identifiers such as `left_knee_flexion` are retained for matching with the API. Blank cells identify unavailable values, including changes without a valid reference. The export omits the clip and coach range.
