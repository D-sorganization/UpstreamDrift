---
title: Anatomical Event Table
tile_id: anatomical_event_table
status: active
---

# Anatomical Event Table

## Purpose

Show the wrist, forearm, trunk and pelvis terms at address, top, pelvis reversal, impact and finish as one read-only table. The desktop dock and the web Analysis Tools page render the same event-table document through one shared view, so the cells are identical for the same bundle.

## Inputs and Method

The desktop dock opens an event-table export (`anatomical_angles.event_table.to_json`, the body `POST /api/biomechanics/anatomical-event-table` returns) with **Open Event Table JSON…**. The web page posts calibrated frames to that route. `anatomical_angles.event_table_view` turns the document into rows; a missing value shows "missing" with its reason.

## Wrist and Forearm Snapshots

After computing a table on the web, open **Wrist and Forearm Snapshots**.
Select a term and pin the top of the backswing. Look at the impact row.
The white outline repeats the reading at the top for that hand. The solid
mark shows the reading at impact. A circle identifies the lead hand and
a square the trail hand. Check the side letter against the golfer’s
handedness.

- Choose **Hands** to isolate one side. The scale stays fixed for the
  selected term and zero stays in the centre. Changing terms refits the
  scale. The limits describe this swing and carry no recommended range.
- Time offsets use the exported timestamps. Rows show separate instants.
  There is no estimate of the path or peak between them.
- Read the sign convention above the plot. Wrist axial rotation and
  forearm pronation are different terms. Expand **Definition and
  Calibration** before comparing sessions.
- A missing reading has no solid mark. If a pin is missing for a hand,
  there is no outline for that hand. Check the full table for reasons
  and for any terms withheld because of incompatible definitions.
- Fitted grip rotation is a model estimate. The export cannot confirm
  an anatomical measurement from a single camera view.

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/The_Physics_of_Golf/quarto/ch04_forces_and_torques.html): *The Physics of Golf — Forces and Torques*.

## Limitations

The table formats the export; it does not detect events or change any angle. An unreadable or invalid file is reported and the table keeps what it showed; no surface substitutes sample data. Angles are software outputs, not clinical measurements.

## See Also

- [Analysis Tools](analysis_tools.md)
