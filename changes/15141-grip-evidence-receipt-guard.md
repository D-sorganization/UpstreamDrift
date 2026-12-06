---
issue: 15141
summary: "Add a unit guard that replays the grip-hand render receipt from live geometry so stale evidence fails CI."
dl_state: "in_review"
next_step: "Independent exact-head re-review of the repair head; human visual disposition remains with the owner."
branch: "cursor/grip-hand-render-mesh-fix-8498"
---

The exact-head review found the committed receipt drifted from the reconciled
geometry (0.074898 m recorded against a 0.0728175 m replay) with nothing gating
it. The regenerated receipt now matches the live renderer inputs, and
test_grip_hand_evidence_receipt.py re-derives every recorded camera limit from
source through apply_equal_axis_limits, so any future geometry drift without a
receipt refresh turns the unit-test-gate red instead of the acceptance review.
No tolerance, limit or source constant changes; the human visual sign-off gate
(#15150 Quality Bar item 4) is untouched and remains open.
