---
issue: 17132
summary: "Add read-only fleet stagnation digest generator: pure snapshot->digest classifier with S1 held-claim quietness (24 h fleet-rule), S2 lease heartbeat (degrades to S1 when no registry), S3 idle-capacity conjunction, S4 growing/draining/frozen queue states, optional S5 quiet PRs; deterministic sorted rendering, unknown as first-class state, named source_errors; 22 pinned unit tests."
dl_state: "in_review"
next_step: "Independent non-codex exact-head review, then arm via safe_arm_pr.py"
branch: "feat/upstreamdrift-17132-slice-12231313"
paths: "src/shared/python/workspace/fleet_stagnation_digest.py,tests/unit/workspace/test_fleet_stagnation_digest_17132.py"
---
