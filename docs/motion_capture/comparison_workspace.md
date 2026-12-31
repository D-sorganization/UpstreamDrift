# Run a Swing Comparison Lesson

Use this combined evaluation build to move from a timing question to a
player handout in one session. Open **Analysis Tools → Biomechanics and
Convention Plots → Compare Two Swings**.

## Start With the Two Examples

1. Choose [Try Driver and Iron](optical_arm_examples.md). These are two
   single trials with different equipment. Use them to learn the controls.
2. Open **Choose Review Tools**. Select **Timing**, **Measurement** or
   **Lesson**. Customize any layout with the individual checkboxes.
   **All Tools** restores every option. Close the chooser to save space.
3. The main event plot and its cursor remain available in every layout.
   Availability depends on the files. For instance, one shared event
   cannot define the two endpoints needed for a phase.
4. Hiding a panel preserves its state and data. Choosing **Clear Clips**
   removes both clips and the reference group, including hidden data.
   The layout lasts for this view. Keep any exports you need before
   leaving. Review identifying details before sharing files.

## Compare Timing Before Shape

Under **Timing**, open [Phase Checkpoints](phase_checkpoints.md).
Choose 20 intervals and exact matching. From top to impact the recordings
span 78 and 84 intervals. The endpoints and midpoint give three pairs.
At the midpoint both happen to use index 436, but the elapsed times
are 108.33 and 116.99 ms.

On the [main plot](trace_review.md) choose **Impact** and open
[Check event timing](event_timing.md). Step one sample forward on A.
The cursor should move by about 2.78 ms. Inspect the effect of shifting
each event one sample. Avoid inferring ball contact from these estimates.

## Inspect Measurements

**Measurement** includes the phase comparison, sustained peaks and
signal area timing. For a peak or area study load a speed or other
suitable nonnegative signal and check the units and gap limit first.
The example angles are useful for checking event alignment. Integrating
an included angle cannot tell a player how far the club travelled.

## Take Home a Sheet

Choose **Lesson** and open [Event Sheet](event_sheet.md).
Include top, impact and tour_baseline_impact. Change **Align At** to
**Tour Baseline Impact**. The original impact is now 2.78 ms earlier
in A and 5.57 ms earlier in B. Save JSON to check the individual sample
indices, then SVG for the player. Switch back to Timing to confirm the
checkpoint settings stayed in place.

For an independent [Reference Group](reference_group.md), choose a
player file, then import one batch per reference golfer. The example
pair cannot stand in for this group. Verify event definitions and
calibration before interpreting any distribution.
