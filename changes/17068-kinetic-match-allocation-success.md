---
issue: 17068
summary: "Fail the kinetic-match verdict when the allocation did not solve, record allocation_success/failed_frames, gate the equilibrium residual on a new config limit, refuse to write zero efforts for unsolved frames, and exit non-zero for an implausible receipt"
dl_state: "in_review"
next_step: "Exact-head review; then the tracker #17068 closes with all three findings fixed"
branch: "e2e-UpstreamDrift-17068/kinetic-match-allocation-success"
paths: "src/shared/python/motion_matching/kinetic_match.py,src/shared/python/motion_matching/multi_engine_torque_allocator.py,src/config/kinetic_match.json,docs/motion_pipeline/kinetic_match.md,tests/unit/motion_matching/test_kinetic_match_15685.py,tests/unit/sim_run/test_kinetic_match_capability_15150.py"
---
