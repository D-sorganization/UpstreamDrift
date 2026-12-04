---
issue: 15682
summary: "apply_grip_config keeps a skinned-hand spec's wrists at the skinned pair posed from the new grip (was snapping them 18.6/6.7 mm back to the capsule offset); a left-handed grip change is the exact mirror of the right-handed one"
dl_state: "in_review"
next_step: "Owner decision: one left-handed club-frame mirror convention (swing plane in club_assembly/skinned_club_hands vs club x-negation in mirrored_spec); strict xfail in test_left_handed_end_to_end_15682 flips when resolved"
branch: "claude/15682-left-handed-e2e"
---
