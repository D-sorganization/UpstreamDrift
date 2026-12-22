---
issue: 17071
summary: "MuJoCo inverse dynamics uses the caller's qacc and external_forces; Drake drift/ZTCF include joint damping and spring force elements"
dl_state: "in_review"
next_step: "UD-Q-02 (gravity holding torque served as ZVCF across Drake/Pinocchio/MuJoCo) is not covered by this change and still needs its own PR"
branch: "agy-lane-17071/fix-17071-id-ztcf-zvcf"
paths: "src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_core.py,src/engines/physics_engines/drake/python/drake_forces.py,src/engines/physics_engines/drake/python/drake_physics_engine.py,tests/unit/engines/mujoco/test_inverse_dynamics.py,tests/engines/drake/test_drake_drift_passive_forces.py,tests/fixtures/models/double_pendulum_damped.urdf,docs/adr/0062-canonical-zvcf-v2-affine-decomposition.md"
---
