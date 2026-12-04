---
issue: 16082
summary: "PR-C1 of epic th_f5086f9eb4f5: new src/shared/python/impact package locates the swept face-ball contact between samples (dt <= 1/60 s), resolves a single linear-and-angular impulse reusing the governed ball_impact primitive, audits linear/angular impulse balance from the emitted states, and emits verified LaunchConditions for ball flight. Review round at a5ba2248 registers the four new shared paths in docs/shared_tools/divergence_inventory.v2.jsonl (regenerated with the governed --write tool), documents impulse_on_club_n_s, and adds tests/unit/impact/test_package_gates.py asserting both CI gates over the package."
dl_state: "in_review"
next_step: "Independent exact-head re-review of the fix commit by a non-Qwen provider (the CHANGES_REQUESTED verdict pins a5ba2248 and is void on the new head), then arm via automerge_guard."
branch: "qwen/16082-pr-c1-swept-impact"
---
