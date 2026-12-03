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

Merging `origin/main` (9c733ca91e) brought in the #16109 telemetry sidecar
frame loop; its acceptance test carried the same stale-module isolation bug
as #16133: it patched `Renderer` onto the module object bound at collection
time, while `mujoco_worker.main` does a late `import mujoco` that resolves
the current `sys.modules["mujoco"]`, so a worker that ran
`test_myosuite_engine.py` first left the real renderer meeting the
SimpleNamespace camera and unit-test-gate (2/3) failed. An earlier head of
this branch carried that retarget; it is **no longer part of this diff**.
Main shipped the same repair independently — `d4dc601903f` (#16145/#16146)
retargets the patch the same way and adds its own stale-swap regression
test, and `5bcb1a52efc` (#16148/#16149) restores the real module in the
polluter. Merging `origin/main` (874c01c2e0f) therefore resolves
`tests/unit/tools/native_viewer_export/test_telemetry_sidecar_16109.py`
to main's version, leaving this PR scoped to the hygiene removal alone.
Verified on the merge: `myosuite` then `telemetry_sidecar` in one process
is 66 passed, and the deletion guard reports the retirement as reviewed.
