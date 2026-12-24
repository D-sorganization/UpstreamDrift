---
issue: 15685
summary: "MuJoCo closure drift Jdot v is now exact (site accelerations at qacc = 0) instead of a central difference, and the ZTCF/ZVCF hand loads are pinned across MuJoCo and Pinocchio at five keyframes"
dl_state: "in_review"
next_step: "K2 receipt and K4 null-space HUD note in a later PR"
branch: "fable/wave-a-15685-exact-closure-drift"
paths: "src/engines/physics_engines/mujoco/python/full_body_model.py,src/shared/python/motion_matching/multi_engine_torque_allocator.py,tests/unit/simulation_backends/test_ztcf_zvcf_cross_engine_15685.py,docs/research/loop_nullspace/contracts_trajectory.md"
---
