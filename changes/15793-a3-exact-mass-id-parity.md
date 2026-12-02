---
issue: 15793
summary: "Add canonical-v2 exact-mass .osim builder and MuJoCo inverse-dynamics parity gate (Slice A3)."
dl_state: "in_review"
next_step: "Merge Slice A3 and proceed to subsequent OpenSim canonical-v2 parity slices."
branch: "ag/15793-a3-exact-mass-id-parity"
---

Added `src/engines/physics_engines/opensim/python/motion_matching/exact_mass_id_parity.py` with `BodyInertialSpec`, `ExactMassOsimBuildResult`, `InverseDynamicsParityReport`, `generate_exact_mass_osim_xml`, and `evaluate_inverse_dynamics_parity` (gating gravity loads and instantaneous inverse-dynamics torques at `relative L2 <= 1e-3` with a `0.01 N*m` floor), verified by TDD unit tests in `tests/unit/engines/opensim/test_exact_mass_id_parity_a3.py`.
