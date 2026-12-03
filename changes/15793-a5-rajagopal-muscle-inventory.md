---
issue: 15793
summary: "Pin the Rajagopal2016 80-muscle inventory and fail-closed inventory gate for Track B (Slice A5)"
dl_state: "in_review"
next_step: "Merge, then land the Track B mass/inertia delta report and RRA bounds slices."
branch: "claude/15793-a5-rajagopal-muscle-inventory"
---

Added `src/engines/physics_engines/opensim/python/motion_matching/rajagopal_muscle_inventory.py`, pinning the 80 `Millard2012EquilibriumMuscle` names and 17 reserve `CoordinateActuator`s of the published `Rajagopal2016.osim` (sha256 `3f5c5f23…6bf4`), with `verify_muscle_inventory` (fails closed on missing, unexpected, duplicate, unpaired, or re-classed muscles and on unreadable files) and `verify_rajagopal_source_digest`. Tests: `tests/unit/engines/opensim/test_rajagopal_muscle_inventory_a5.py`.
