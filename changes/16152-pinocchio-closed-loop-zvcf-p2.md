---
issue: 16152
summary: "Pinocchio closed-loop zvcf/2 adapter delegating to the P1 KKT split, with an analytic 4-bar oracle"
---

P2 Pinocchio slice: `pinocchio_closed_loop_zvcf.py` validates closed-loop operators and delegates to the P1 `decompose_affine_constrained`; `evaluate_4bar_analytic_oracle` is an independent null-space oracle; the engine gains `compute_closed_loop_zvcf_decomposition`.
