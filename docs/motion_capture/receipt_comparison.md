# Compare Matching Receipts and Fit Errors

Open **Matched Swing Results** and select the run to investigate. Choose
**Compare Receipts**, then pick a reference from the filtered list. The
reference is A and the selected run is B. Both come from the loaded
ledger. Opening this panel makes no further requests.

## Establish the Recording

Expand **Identifiers** for each run. The indicator compares complete
64-digit hexadecimal keys only. It cannot authenticate an input.
The ledger can use a model, specification or bundle identifier in the
candidate field. A label such as “driver” identifies neither a person
nor a particular recording.

Inspect the original receipts. Establish the source file and processing
run, clock, range, marker definitions and metric calculation. For an RW3
claim, check that the source manifest and conversion evidence link the
raw file to this run. A similar name, duration or identifier is insufficient.

## Read the Bars

The four marker errors share a scale from zero to the largest displayed
marker error. Pelvis yaw has its own degree scale. Missing, negative and
nonfinite errors show as missing. The ledger can map several metrics
into one field. Club may come from a marker set, a cluster or the final
clubhead error. A yaw entry may be one difference instead of an RMSE.
Check the original definition.

When the lane, capture label, profile and positive horizon agree, confirm
the source and measurement checks to see B minus A. For example, a drop
from 10 to 7 mm reads −3 mm. It says nothing about whether the player
improved. The original verdicts and qualification notes still apply.

Both receipts must name a model profile. If either is blank, review
the runs individually. The comparison retains receipt identifiers,
horizons and qualification notes, and hides paired fit readings. There
is no manual override. If both profiles are named but disagree, or if
another required condition fails, the reported values remain available
without comparison bars or signed differences.

Changing the selected run, replacing the ledger or filtering the reference
out of the list clears that comparison. A new pair needs its own check.
