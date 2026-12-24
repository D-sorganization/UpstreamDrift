---
issue: 17218
summary: "Re-measure the Shadow thumb pad ceiling: publish 0.062 in the settings JSON to match the hand-off table, decompose the gap as axial, and bind the two documents with a unit-gate contract test"
---

## Behaviour

`capsule_pad_divergence_thumb_max_m` was 0.038 in
`scripts/config/grip_shadow_hand_visual.json` while
`docs/development/full_body_models/hand_handoff/shadow.md` published 0.062 for the
same key. Both values are unchanged since #15143, so
`test_shadow_thumb_pad_divergence_documented_gap` has been red since it landed —
and invisible, because the test is `slow`-marked and the PR unit gate runs
`-m "not slow"`. The Shadow thumb pad gap measures 0.0601 m (lead) and 0.0578 m
(trail) at grip radius 0.0118 m for the legacy spec, identical at shaft roll
0/±20°.

The gap is axial, not radial: 0.0594 m of the lead 0.0601 m is along the shaft
axis and 0.0094 m across it (trail 0.0577 / 0.0024), because the Shadow distal
thumb phalanx spans shaft stations the capsule thumb stub does not. Neither
shipped number was a measurement: the hand-off table is stale in other rows too
(`anthropometry.breadth_scale` 0.52 against the JSON's 1.0,
`club_penetration_tolerance_m` 0.012 against 0.004).

## Decision

The ceiling is re-measured rather than the geometry re-posed. 0.062 is the
worst measured case (0.0601 m) plus a 0.0019 m margin, which is smaller than the
margin any sibling finger carries (index 0.039 over 0.0306, little 0.039 over
0.0254, middle 0.015 over 0.0083, ring 0.013 over 0.0080), so it is the tightest
ceiling in the family that still reflects the designed axial offset. Moving the
Shadow thumb ~22 mm down the shaft to satisfy 0.038 is an appearance change that
needs owner visual QC, not a lane fix.

## Guards Added

- `pad_divergence_components_m()` in `shadow_capsule_compare`, sharing one
  `_pad_divergence_vector` with `per_finger_capsule_divergence_m` (DRY).
- The slow thumb test now also requires 90 % of the gap to lie on the shaft
  axis, so a radial/azimuthal drift cannot hide under the axial ceiling.
  Axis-swap mutant gives `axial=0.00246 < 0.9 * 0.06012` and fails.
- `tests/unit/model_appearance/hand_backends/test_shadow_thumb_ceiling_doc_contract.py`
  (unit, not slow, so the PR gate runs it) fails if the JSON and the hand-off
  table disagree again. Red at parent with `assert 0.038 == 0.062`.
