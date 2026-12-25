---
issue: 17132
summary: "Add S6 O6/I2 dev-log signal to the fleet stagnation digest: claimed issues without an active dev-log entry are stagnant, exact-bool flag validated (int/NaN/inf/str/missing rejected), duplicates unknown, and verify_digest recomputes S6 verdicts from metrics.has_devlog_entry with forged-record tests."
dl_state: "in_progress"
next_step: "Independent exact-head review, then arm via safe_arm_pr.py"
branch: "feat/upstreamdrift-17132-slice-6426"
paths: "src/shared/python/workspace/fleet_stagnation_digest.py,tests/unit/workspace/test_fleet_stagnation_digest_17132.py,tests/unit/workspace/test_fleet_stagnation_digest_verify_17132.py"
---
