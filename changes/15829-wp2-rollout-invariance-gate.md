---
issue: 15829
summary: "WP-2 physics-invariance CI gate for the skinned CC0 body (#15829): body_skin_layer gains seeded_rollout_digest (SHA-256 over a fixed-seed two-second stock mj_step trace) and colliding_visual_geoms (every geom the appearance adds must compile non-colliding in a visual group); test_mujoco_body_skin proves plain/loft/skinned digests alike with two negative controls so neither half can pass by luck"
dl_state: "in_progress"
next_step: "independent exact-head review by a non-Qwen provider, then arm via safe_arm_pr.py"
branch: "qwen-ud-15829/wp2-invariance-gate"
paths: "src/engines/physics_engines/mujoco/python/body_skin_layer.py,tests/unit/motion_matching/test_mujoco_body_skin.py"
---
