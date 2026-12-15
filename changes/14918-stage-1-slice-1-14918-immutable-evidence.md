---
issue: 14918
summary: "Stage 1 Slice 1 (#14918): immutable evidence-gated AdmittedAnchor contract (q, v, a, tau, lambda) preserving the acceptance.py G1/G2/G3 horizon locks, plus a deterministic open-loop RK4 independent replay verifier that fails closed on feedback leakage, state resets, bool/non-finite coercion, manifold breaks, q-only fits, solver stagnation and gate downgrades. Refs epic #14918; closing slices for S1-2/S1-4 remain open."
next_step: "Slice 2: warm_start_qualifier wiring for Stage-2 NSX consumers; independent exact-head review by a non-Qwen provider, then arm."
branch: "qwen-ud-14918-stage1-anchor-replay"
paths: "src/shared/python/motion_matching/anchor_contract.py,src/shared/python/motion_matching/independent_replay.py,src/shared/python/motion_matching/__init__.py,tests/motion_matching/test_stage1_anchor_gate_and_replay_14918.py"
---
