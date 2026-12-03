---
issue: 15793
summary: "Publish exact Track B vs. canonical-v2 segment mass/inertia deltas with physicality findings (Slice A5)"
dl_state: "in_review"
next_step: "Merge, then land the RRA mass-adjustment and residual bounds contract."
branch: "claude/15793-a5-track-b-mass-inertia-delta"
---

Added `src/engines/physics_engines/opensim/python/motion_matching/track_b_mass_inertia_delta.py`: `SegmentInertials` (exact as-read inertials), `track_b_inertials_from_osim`, `build_mass_inertia_delta_report` (exact per-segment mass, CoM, and inertia-tensor `track_b - canonical` differences over an explicit one-to-one body map, publishing unmapped bodies on both sides and total-mass deltas), and `inertia_physicality_findings`, which reports without repair the bodies the A3 inertia contract rejects — the published Rajagopal2016 `toes_r`/`toes_l` inertia lies exactly on `Ixx + Izz == Iyy`. Tests: `tests/unit/engines/opensim/test_track_b_mass_inertia_delta_a5.py`.
