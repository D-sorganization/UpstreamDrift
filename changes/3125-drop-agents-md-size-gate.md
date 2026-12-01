---
issue: 3125
summary: "Drop the AGENTS.md size-budget test added by UpstreamDrift#16135 per unanimous panel th_2cfe81dcd4a8, preserving the trim itself."
dl_state: "in_review"
next_step: "Independent exact-head review by another provider, then merge."
branch: "qwen/ud-16135-strip-agents-size-gate"
---

Issue field cites the cross-repository epic `Repository_Management#3125`
(Day-2 plan Lever 4 / WP-3); the removal was ordered by fleet panel
th_2cfe81dcd4a8 (2026-12-01, unanimous) and no UpstreamDrift issue exists —
the fleet hard stop forbids filing one.

`tests/unit/repo_hygiene/test_agents_md_size.py` was net-new in merged PR
#16135 and the panel ordered the new gate removed: the AGENTS.md word budget
is operator policy, not a repo test-suite invariant. The trimmed AGENTS.md
itself is preserved; only the dead file reference in its Maintaining This
File section is dropped. No other source, docs page, or workflow references
the deleted test; the prior fragment `3125-agents-md-4k-trim.md` stays as the
historical record of #16135.

The deleted-test guard records this intentional retirement in
`scripts/config/reviewed_test_deletions.json`, referencing PR #16137 and the
panel rationale. The guard does not consume the PR's deletion-acknowledgment
label. Local validation reproduces the guard failure before the manifest
entry and passes with an empty unreviewed-deletions output after the entry.
