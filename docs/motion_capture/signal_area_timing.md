# Signal Area Timing

In [Compare Two Swings](trace_review.md), choose the same nonnegative
quantity for two swings. Try club rotation speed or the magnitude of a
hand velocity. Align both at an event you can identify reliably. Expand
**Signal Area Timing** and choose how many milliseconds to include
before the event. The plot window limits the longest available interval.

## Reading the Clock

Both curves start at zero and reach 100% at the selected event. Each
uses its own total area over the same interval. A uses a solid line
and circles. B uses a dashed line and squares. Each bar spans the time
from 25% to 75%. The white tick shows the first time half the area has
accumulated. A later tick places more of the signal near the event.

For a constant nonzero speed across 200 ms the halfway mark is at
−100 ms. For a linear ramp from zero to peak speed over the same
interval it is at about −58.6 ms. Doubling either speed leaves both
times unchanged. Read the main graph for absolute speed.

## Method and Limits

The viewer uses elapsed time and linear interpolation between adjacent
samples. It clips the first segment at the window edge, integrates
trapezoids and solves for each crossing within its segment. A plateau
uses the first crossing. The display gives estimates to 0.1 ms. That
precision can exceed the resolution of the original recording. Compare
the difference with the widest sample interval and vary the window.

A negative reading, explicit gap, zero total or missing part of the
interval prevents a comparison. The viewer cannot detect an omitted
row in an irregular clock. Mark missing samples as null. Check the
definition and baseline of both channels. An offset changes the timing
even if the underlying movement is unchanged.

Use the result to ask when the signal builds. It does not establish
efficiency, energy, net rotation or a preferred technique. A peak-speed
anchor can occur before or after contact. Verify contact separately.
