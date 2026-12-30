# Reading Turn Angles in Matched Swings

In **Matched Swings** (`/tools/matched-swings`), choose a result, then
**Review turn angles** under the replay. The viewer uses the same request
as **View Receipt JSON**. Legacy receipts without a usable `turn_block/v1`
remain accessible in the JSON view.

## Comparing a Recording and a Reconstruction

Choose **Top** and **Upper trunk**. Read both diagrams from above. The solid
line with a circular endpoint is the pelvis. The dashed line with a diamond
is the selected upper line. Clockwise is positive. Each line starts at zero
at address. Length and endpoint shape identify the lines and carry no
information about body dimensions.

The shaded sector shows the signed separation between the two marked
endpoints. Use the numeric readout for the exact direction and for angles
outside one revolution. The sector disappears at zero, when the separation
is unknown or when its magnitude reaches a full revolution.

Switch to **Shoulder girdle** to see how including shoulder movement changes
the separation. A model can use joint centres where the recording uses
surface markers. Check the names, model source and qualification before
drawing a conclusion. A model reconstruction represents a compute result
for the selected run. It supplies no professional target or success score.

## Checking Timing and Coverage

- **Address**, **Top** and **Impact estimate** are discrete receipt events.
  The timestamp follows the capture. An exported GIF can have different
  timing. The impact estimate does not establish ball contact.
- **Independent maxima** are the individual peaks in the address-to-impact
  interval. These can occur on different frames. The viewer shows them in
  text, with no combined peak pose.
- Coverage and filled marker samples refer to the complete trial. For
  example, 100% valid after filling can include interpolated samples.
  Unavailable angles stay blank on the diagram.
- The viewer checks the run ID, event order, angle types and same-event
  separation arithmetic. If a receipt fails these checks, inspect the
  original JSON and output qualifications. Selecting another run clears the
  previous turn view.
