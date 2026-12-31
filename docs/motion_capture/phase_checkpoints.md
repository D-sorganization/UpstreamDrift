# Compare Two Swing Phases

Open **Analysis Tools → Biomechanics and Convention Plots → Compare Two
Swings**. Load the reference (A) and player (B) as [GolfMetrics
exports](trace_review.md). Choose a shared scalar. Open **Phase Checkpoints**
when the recordings have at least two shared events.

## Separate Shape From Timing

Choose the start and end of the phase in capture order. The default is
top to impact when both names occur in both files. Check the definitions
of these events, the club, calibration, handedness and measurement protocol
before comparing golfers. Choose linear quantities. Wrapped angles can
make a small change look like a jump of nearly a full turn.

The bars show actual duration. The chart places both recordings on the
same percentage scale. A circle shows A and a diamond shows B. The slider
and arrow keys select a checkpoint. The readout gives the recorded value,
elapsed time from that recording's start event, actual percentage and
zero-based sample index. The difference subtracts A from B. Moving the
checkpoint leaves the separate event-time plot alone.

## Check the Samples

Choose four, ten or twenty intervals and a tolerance of zero, one or
2.5 percentage points. A sample goes to its nearest checkpoint. An exact
boundary belongs to the earlier checkpoint. Within a checkpoint the closest
sample wins, with ties going to the earlier recording time. Calculations
allow one billionth of a percentage point for clock rounding.

A gap means the selected sample lacks the measurement. A missing sample
means none fell within tolerance. Neither permits a difference. A lone
circle or diamond means that only one recording supplies a value.
The chart never draws a connecting trace through unmeasured checkpoints.

For example, halfway through a 200 ms reference and a 300 ms player phase,
the targets are 100 ms and 150 ms. A player observation at 147 ms is at
49%. It qualifies at one percentage point if it is the nearest reading.
Choose **Exact** to see if the difference still has support. Equal
progress alone cannot establish equal poses, a performance target or a
verified professional reference.
