---
issue: 15793
summary: "Add staged Track A4 torque-driven forward dynamics parity gate for OpenSim."
dl_state: "in_review"
next_step: "Merge Track A4 parity gate and proceed to Track A5 Rajagopal scaling."
branch: "ag/15793-a4-forward-dynamics-parity"
---

Added `src/engines/physics_engines/opensim/python/motion_matching/forward_dynamics_parity.py` with frozen contracts (`ForwardDynamicsTolerances`, `StageParityOutcome`, `ForwardDynamicsStageInputs`, `ForwardDynamicsParityReport`) and `evaluate_forward_dynamics_parity`, enforcing strict sequenced parity across `free_motion`, `two_hand_closed_grip`, `flexible_shaft`, and `ground_contact` with downstream `"blocked_by_upstream"` gating, verified by `tests/unit/engines/opensim/test_forward_dynamics_parity_a4.py`.
