---
issue: 16632
summary: "Fail-closed optimiser input contracts: ImpactTolerance and OptimiserConfig reject invalid settings, solve_impact_trajectory rejects non-finite or non-increasing inputs before rollout, the trust-region optimiser rejects an unobservable seed, and impact_optimization exports the acceptance facade."
dl_state: "in_review"
next_step: "Independent exact-head review, then arm and merge"
branch: "fix/16632-optimiser-input-contracts"
paths: "src/shared/python/impact_optimization,tests/unit/impact_optimization"
---
