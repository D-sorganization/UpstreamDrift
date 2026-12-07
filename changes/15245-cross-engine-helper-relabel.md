---
issue: 15245
summary: "Relabel cross-engine helper tests, retire dead forward-sim harness, align CI claims"
dl_state: "in_review"
next_step: "Independent exact-head review of the repaired head, then arm through the merge queue."
branch: "cursor/cross-engine-helper-relabel-15245-2d97"
---

Retired the unused `_run_engine` reporting harness, renamed the helper module,
documented the claim-to-CI matrix, and corrected workflow and gate docstrings.
The retirement is registered in `scripts/config/reviewed_test_deletions.json`
so the merge-queue tier's deleted-test guard accepts it.
