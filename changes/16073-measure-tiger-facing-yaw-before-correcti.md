---
issue: 16073
summary: "Measure Tiger facing yaw before correction, rotate the fitted pose by it, and let the aligned overlay manifest record failures"
dl_state: "in_review"
next_step: "Independent exact-head review, then 5-keyframe visual QC on 9i7ok4rVkVM to close #16056 and #15837"
branch: "qwen/16073-tiger-facing-fix"
paths: "src/shared/python/shadow_tracker/tiger_trajectory_fitter.py, src/shared/python/shadow_tracker/tiger_overlay_render.py, tests/unit/shadow_tracker/test_tiger_facing_guard_16073.py, tests/unit/shadow_tracker/test_tiger_facing_and_overlay_16056.py"
---
